"""Límite de tasa hacia el Hub: cubo de fichas por modelo, Retry-After exacto y cabeceras X-RateLimit."""
import asyncio

import pytest

from app import hub_ratelimit as rl


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def test_la_rafaga_pasa_y_la_siguiente_espera():
    c = Clock(); lim = rl.RateLimiter(rate=5, burst=10, clock=c)
    assert [lim.try_acquire() for _ in range(10)] == [0.0] * 10        # ráfaga de 10 sin esperar
    wait = lim.try_acquire()
    assert wait == pytest.approx(0.2)                                   # 1 ficha cada 1/5 s


def test_el_cubo_se_rellena_con_el_tiempo_sin_pasar_de_la_capacidad():
    c = Clock(); lim = rl.RateLimiter(rate=5, burst=10, clock=c)
    for _ in range(10):
        lim.try_acquire()
    c.t += 0.4                                                          # 2 fichas
    assert lim.try_acquire() == 0.0 and lim.try_acquire() == 0.0 and lim.try_acquire() > 0
    c.t += 100                                                          # mucho tiempo: tope = capacidad
    assert [lim.try_acquire() for _ in range(10)] == [0.0] * 10 and lim.try_acquire() > 0


def test_tasa_sostenida_no_supera_la_configurada():
    c = Clock(); lim = rl.RateLimiter(rate=2, burst=2, clock=c)
    enviados = 0
    for _ in range(200):                                                # 20 s simulados a pasos de 0,1 s
        while lim.try_acquire() == 0.0:
            enviados += 1
        c.t += 0.1
    assert enviados <= 2 + 2 * 20 + 1                                   # ráfaga + tasa x tiempo


def test_rate_cero_desactiva_el_limite():
    lim = rl.RateLimiter(rate=0, burst=1)
    assert all(lim.try_acquire() == 0.0 for _ in range(1000))


def test_tras_un_429_todo_el_proceso_espera_y_el_cubo_queda_vacio():
    c = Clock(); lim = rl.RateLimiter(rate=5, burst=10, clock=c)
    lim.penalize(3)
    assert lim.try_acquire() == pytest.approx(3)
    c.t += 3
    assert lim.try_acquire() > 0                                        # el cubo se vació: no vuelve la ráfaga
    c.t += 0.2
    assert lim.try_acquire() == 0.0


def test_penalizar_no_acorta_una_pausa_mas_larga_y_esta_acotada():
    c = Clock(); lim = rl.RateLimiter(rate=5, burst=10, clock=c)
    lim.penalize(10); lim.penalize(2)
    assert lim.try_acquire() == pytest.approx(10)
    lim.penalize(9999)
    assert lim.try_acquire() <= 60.0


def test_acquire_espera_de_verdad():
    lim = rl.RateLimiter(rate=50, burst=1)
    async def go():
        t0 = asyncio.get_event_loop().time()
        for _ in range(4):
            await lim.acquire()
        return asyncio.get_event_loop().time() - t0
    assert asyncio.run(go()) >= 0.05                                    # 3 esperas de 20 ms


def test_un_limitador_por_modelo_y_se_reutiliza():
    rl.reset_limiters()
    a = rl.limiter_for("m1", 2, 4); b = rl.limiter_for("m2", 2, 4)
    assert a is not b and rl.limiter_for("m1", 2, 4) is a
    assert rl.limiter_for("m1", 3, 4) is not a                          # si cambia la configuración, se recrea


@pytest.mark.parametrize("raw,esperado", [("200ms", 0.2), ("1.5s", 1.5), ("2", 2.0), (" 750 ms ", 0.75), (None, None), ("x", None)])
def test_parse_duration(raw, esperado):
    assert rl.parse_duration(raw) == esperado


def test_retry_after_lo_lee_acotado_y_tolera_basura():
    assert rl.retry_after({"Retry-After": "7"}) == 7.0
    assert rl.retry_after({"retry-after": "9999"}) == 60.0
    assert rl.retry_after({"Retry-After": "mañana"}) is None
    assert rl.retry_after({}) is None


def test_backoff_con_retry_after_es_exacto_mas_un_desfase_pequeno():
    for _ in range(50):
        assert 5.0 <= rl.backoff(0, {"Retry-After": "5"}) <= 5.25


def test_backoff_sin_cabecera_crece_y_esta_acotado():
    assert rl.backoff(0) < rl.backoff(4)
    assert rl.backoff(30) <= 30.0 * 1.25


def test_529_y_429_se_reintentan_y_los_errores_del_cliente_no():
    assert {429, 529, 503} <= rl.RETRY_STATUS and not ({400, 401, 403, 404} & rl.RETRY_STATUS)


def test_note_response_frena_si_no_quedan_peticiones_base():
    c = Clock(); lim = rl.RateLimiter(5, 10, clock=c)
    rl.note_response(lim, {"X-RateLimit-Remaining-Requests": "3", "X-RateLimit-Reset-Requests": "1s"})
    assert lim.try_acquire() == 0.0                                     # quedan: no se frena
    rl.note_response(lim, {"X-RateLimit-Remaining-Requests": "0", "X-RateLimit-Reset-Requests": "200ms"})
    assert lim.try_acquire() == pytest.approx(0.2)
    rl.note_response(lim, {"X-RateLimit-Remaining-Requests": "basura"})  # no revienta


# ── cableado en RemoteBackend ──────────────────────────────────────────────
def test_remote_backend_pausa_el_modelo_tras_un_429_y_respeta_retry_after():
    import asyncio
    import httpx
    from app.remote_backend import RemoteBackend
    rl.reset_limiters()
    n, esperas = [], []

    def handler(req):
        n.append(1)
        if len(n) == 1:
            return httpx.Response(529, headers={"Retry-After": "2"})
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.1, 0.2]}]})

    async def sleep(x):
        esperas.append(x)
    rb = RemoteBackend(base_url="http://x", api_key="k", embed_model="m-embed", rerank_model="", dim=2,
                       transport=httpx.MockTransport(handler), sleep=sleep, rate=5.0, burst=10)
    vec, _ = asyncio.run(rb.embed(["hola"]))
    assert len(n) == 2 and vec == [[0.1, 0.2]]
    assert any(2.0 <= e <= 2.25 for e in esperas)                # el 529 se reintenta y espera lo que pidió el Hub
    assert rl.limiter_for("m-embed", 5.0, 10).try_acquire() > 0  # y el modelo queda en pausa para todos
