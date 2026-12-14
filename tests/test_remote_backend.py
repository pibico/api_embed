"""Backend remoto de api_embed (IONOS AI Model Hub u otra API compatible con OpenAI)."""
import asyncio
import importlib
import json
import sys

import httpx
import pytest

from app.remote_backend import RemoteBackend, RemoteBackendError, strip_e5_prefix

DIM = 4


def _backend(handler, **kw):
    kw.setdefault("dim", DIM)
    kw.setdefault("retries", 3)
    esperas = []

    async def sleep(s):
        esperas.append(s)

    b = RemoteBackend("https://hub.test/v1", "clave", "bge-m3", "reranker",
                      transport=httpx.MockTransport(handler), sleep=sleep, **kw)
    b.esperas = esperas
    return b


def _emb_handler(registro=None, dim=DIM):
    def h(req):
        body = json.loads(req.content)
        if registro is not None:
            registro.append(body)
        # índices desordenados a propósito: el backend tiene que reordenar por «index»
        filas = [{"index": i, "embedding": [float(len(t))] + [0.0] * (dim - 1)}
                 for i, t in enumerate(body["input"])]
        return httpx.Response(200, json={"data": list(reversed(filas))})
    return h


def run(coro):
    return asyncio.run(coro)


def test_embed_reordena_y_parte_en_lotes_manteniendo_el_orden():
    visto = []
    b = _backend(_emb_handler(visto), batch=2)
    textos = ["a", "bb", "ccc", "dddd", "eeeee"]
    vecs, trunc = run(b.embed(textos))
    assert [v[0] for v in vecs] == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert sorted(len(x["input"]) for x in visto) == [1, 2, 2]
    assert trunc == [False] * 5
    assert all(x["model"] == "bge-m3" for x in visto)


def test_embed_quita_los_prefijos_de_e5_y_no_manda_vacios():
    visto = []
    b = _backend(_emb_handler(visto))
    run(b.embed(["query: hola", "passage: mundo", ""]))
    assert visto[0]["input"] == ["hola", "mundo", " "]
    assert strip_e5_prefix("query: x") == "x" and strip_e5_prefix("otro") == "otro"


def test_embed_trunca_y_lo_avisa():
    visto = []
    b = _backend(_emb_handler(visto), embed_max_chars=5)
    vecs, trunc = run(b.embed(["1234567890", "123"]))
    assert trunc == [True, False]
    assert visto[0]["input"] == ["12345", "123"]


def test_embed_rechaza_otra_dimension():
    b = _backend(_emb_handler(dim=8))
    with pytest.raises(RemoteBackendError, match="dimensiones"):
        run(b.embed(["x"]))


def test_reintenta_ante_429_respetando_retry_after():
    n = {"i": 0}

    def h(req):
        n["i"] += 1
        if n["i"] < 3:
            return httpx.Response(429, headers={"retry-after": "2"}, text="slow down")
        return _emb_handler()(req)

    b = _backend(h)
    vecs, _ = run(b.embed(["x"]))
    assert len(vecs) == 1 and n["i"] == 3
    assert b.esperas == [2.0, 2.0]


def test_429_sostenido_acaba_en_429_para_el_cliente():
    b = _backend(lambda r: httpx.Response(429, text="no"), retries=2)
    with pytest.raises(RemoteBackendError) as e:
        run(b.embed(["x"]))
    assert e.value.status == 429 and len(b.esperas) == 2


@pytest.mark.parametrize("codigo,esperado", [(401, 502), (404, 502), (400, 400), (422, 400)])
def test_los_4xx_no_se_reintentan(codigo, esperado):
    n = {"i": 0}

    def h(req):
        n["i"] += 1
        return httpx.Response(codigo, text="x")

    b = _backend(h)
    with pytest.raises(RemoteBackendError) as e:
        run(b.embed(["x"]))
    assert e.value.status == esperado and n["i"] == 1 and b.esperas == []


def test_un_fallo_de_red_se_reintenta():
    n = {"i": 0}

    def h(req):
        n["i"] += 1
        if n["i"] == 1:
            raise httpx.ConnectError("caído")
        return _emb_handler()(req)

    assert len(run(_backend(h).embed(["x"]))[0]) == 1 and n["i"] == 2


def test_rerank_alinea_por_index_y_rellena_con_cero():
    def h(req):
        body = json.loads(req.content)
        assert body["documents"][1] == " " and body["model"] == "reranker"
        return httpx.Response(200, json={"results": [
            {"index": 2, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.2}]})

    assert run(_backend(h).rerank("q", ["a", "", "c"])) == [0.2, 0.0, 0.9]


def test_rerank_sin_modelo_configurado_da_503():
    b = RemoteBackend("https://h/v1", "k", "bge-m3", "", transport=httpx.MockTransport(lambda r: None))
    with pytest.raises(RemoteBackendError) as e:
        run(b.rerank("q", ["a"]))
    assert e.value.status == 503


def test_exige_url_y_clave():
    with pytest.raises(RuntimeError):
        RemoteBackend("", "k", "m", "r")
    with pytest.raises(RuntimeError):
        RemoteBackend("https://h", "", "m", "r")


# ── integración con la app ──────────────────────────────────────────────────
@pytest.fixture
def app_remota(monkeypatch, tmp_path):
    (tmp_path / "logs").mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("EMBED_BACKEND", "remote")
    monkeypatch.setenv("EMBED_API_KEY", "clave-propia")
    monkeypatch.setenv("EMBED_REMOTE_BASE_URL", "https://hub.test/v1")
    monkeypatch.setenv("EMBED_REMOTE_API_KEY", "k")
    monkeypatch.setenv("EMBED_REMOTE_MODEL", "bge-m3")
    monkeypatch.setenv("RERANK_REMOTE_MODEL", "reranker")
    monkeypatch.setenv("EMBED_DIM", str(DIM))
    sys.modules.pop("app.main", None)
    mod = importlib.import_module("app.main")
    yield mod
    sys.modules.pop("app.main", None)


def _cliente(mod, handler):
    from fastapi.testclient import TestClient
    mod._REMOTE._http = httpx.AsyncClient(transport=httpx.MockTransport(handler),
                                          headers=mod._REMOTE._http.headers)
    return TestClient(mod.app)


def test_app_remota_no_importa_torch_y_sirve_vectors(app_remota):
    assert "torch" not in sys.modules and "sentence_transformers" not in sys.modules
    c = _cliente(app_remota, _emb_handler())
    r = c.post("/api/v1/vectors", headers={"X-API-Key": "clave-propia"},
               json={"texts": ["hola", "mundo!"], "kind": "query"})
    assert r.status_code == 200
    d = r.json()
    assert d["model"] == "bge-m3" and d["model_version"] == "bge-m3@remote"
    assert d["dim"] == DIM and [v[0] for v in d["vectors"]] == [4.0, 6.0]
    assert d["truncated"] == [False, False]


def test_app_remota_rechaza_la_clave_heredada(app_remota):
    c = _cliente(app_remota, _emb_handler())
    assert c.post("/api/v1/vectors", headers={"X-API-Key": "mi-embedding"},
                  json={"texts": ["x"]}).status_code == 401


def test_app_remota_rerank_y_errores_del_proveedor(app_remota):
    def h(req):
        if req.url.path.endswith("/rerank"):
            return httpx.Response(200, json={"results": [{"index": 0, "relevance_score": 0.7}]})
        return httpx.Response(401, text="mala clave")

    c = _cliente(app_remota, h)
    hd = {"X-API-Key": "clave-propia"}
    r = c.post("/api/v1/rerank", headers=hd, json={"query": "q", "passages": ["p"]})
    assert r.status_code == 200 and r.json() == {"scores": [0.7], "model": "reranker"}
    assert c.post("/api/v1/vectors", headers=hd, json={"texts": ["x"]}).status_code == 502


def test_app_remota_health_sin_gpu(app_remota):
    c = _cliente(app_remota, _emb_handler())
    d = c.get("/api/v1/health").json()
    assert d["backend"] == "remote" and d["gpu"]["device"] == "remote"
    assert d["endpoints"]["embeddings"]["model"] == "bge-m3"


def test_remoto_sin_clave_propia_no_arranca(monkeypatch, tmp_path):
    (tmp_path / "logs").mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("EMBED_BACKEND", "remote")
    monkeypatch.delenv("EMBED_API_KEY", raising=False)
    sys.modules.pop("app.main", None)
    with pytest.raises(RuntimeError, match="EMBED_API_KEY"):
        importlib.import_module("app.main")
    sys.modules.pop("app.main", None)


def test_backend_desconocido_no_arranca(monkeypatch, tmp_path):
    (tmp_path / "logs").mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("EMBED_BACKEND", "gpu")
    sys.modules.pop("app.main", None)
    with pytest.raises(RuntimeError, match="local.*remote"):
        importlib.import_module("app.main")
    sys.modules.pop("app.main", None)
