"""Límite de tasa hacia el IONOS AI Model Hub (cliente), por modelo.

Qué dice IONOS (docs.ionos.com, «Rate limits», leído el 14/12/2026): **5 peticiones/s por modelo, con
ráfaga de hasta 10**, y el límite es **por contrato**, no por usuario ni por proceso. Cada modelo tiene su
propio presupuesto (chat y completions de un mismo modelo lo comparten; listar modelos va aparte).
Al pasarse devuelve 429 con `Retry-After` (segundos); 529 es sobrecarga de plataforma, también con
`Retry-After`, y bajar la tasa no lo arregla. Las respuestas traen `X-RateLimit-Remaining-Requests` y
`X-RateLimit-Reset-Requests` para frenar ANTES de chocar.

Por qué no basta un semáforo: limita las llamadas SIMULTÁNEAS, y con respuestas de 100-300 ms (vectores)
cuatro en vuelo son decenas por segundo. Aquí se limita la TASA.

Reparto: el presupuesto es del contrato, y cada proceso con su propio limitador solo ve el suyo. Por eso
la tasa por defecto es una FRACCIÓN del presupuesto (cada servicio documenta la suya): la suma de los
procesos que usan un mismo modelo debe quedar por debajo de 5/s de base y 10 de ráfaga.

Este fichero es idéntico en los repos que hablan con el Hub (api_chat, api_embed, api_whisper,
api_convert): si cambia en uno, cambia en todos.
"""
from __future__ import annotations

import asyncio
import random
import re
import time
from typing import Callable, Dict, Mapping, Optional

# 429: se superó el límite. 529: la plataforma está sobrecargada (no es culpa de nuestra tasa).
RETRY_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 529})
_MAX_WAIT = 60.0


class RateLimiter:
    """Cubo de fichas asíncrono. `rate` fichas/s con capacidad `burst`; rate <= 0 lo desactiva.

    Sin cerrojo a propósito: la comprobación y el descuento no tienen ningún `await` en medio, así que en
    un solo bucle de eventos son atómicos. No es seguro entre hilos."""

    def __init__(self, rate: float, burst: int, clock: Callable[[], float] = time.monotonic) -> None:
        self.rate = float(rate)
        self.capacity = max(1, int(burst))
        self._clock = clock
        self._tokens = float(self.capacity)
        self._last = clock()
        self._pause_until = 0.0

    def _refill(self, now: float) -> None:
        self._tokens = min(float(self.capacity), self._tokens + (now - self._last) * self.rate)
        self._last = now

    def try_acquire(self) -> float:
        """0.0 si hay ficha (y la consume); si no, los segundos que hay que esperar."""
        if self.rate <= 0:
            return 0.0
        now = self._clock()
        if now < self._pause_until:
            return self._pause_until - now
        self._refill(now)
        if self._tokens >= 1.0:
            self._tokens -= 1.0
            return 0.0
        return (1.0 - self._tokens) / self.rate

    async def acquire(self) -> None:
        while True:
            wait = self.try_acquire()
            if wait <= 0:
                return
            await asyncio.sleep(wait)

    def penalize(self, seconds: float) -> None:
        """Pausa TODAS las peticiones de este proceso a este modelo `seconds` y vacía el cubo.

        Tras un 429/529 no sirve que cada petición espere por su cuenta: reintentarían a la vez."""
        if seconds <= 0:
            return
        now = self._clock()
        self._pause_until = max(self._pause_until, now + min(seconds, _MAX_WAIT))
        self._tokens = 0.0
        self._last = self._pause_until      # el cubo empieza a llenarse al TERMINAR la pausa, no durante


_LIMITERS: Dict[str, RateLimiter] = {}


def limiter_for(model: str, rate: float, burst: int) -> RateLimiter:
    """Un limitador por modelo (el límite de IONOS es por modelo) y por proceso."""
    lim = _LIMITERS.get(model)
    if lim is None or lim.rate != float(rate) or lim.capacity != max(1, int(burst)):
        lim = _LIMITERS[model] = RateLimiter(rate, burst)
    return lim


def reset_limiters() -> None:
    _LIMITERS.clear()


_DURATION = re.compile(r"^\s*([0-9]*\.?[0-9]+)\s*(ms|s)?\s*$")


def parse_duration(value: Optional[str]) -> Optional[float]:
    """'200ms' -> 0.2; '1.5s' -> 1.5; '2' -> 2.0; None/ilegible -> None."""
    if value is None:
        return None
    m = _DURATION.match(str(value))
    if not m:
        return None
    n = float(m.group(1))
    return n / 1000.0 if m.group(2) == "ms" else n


def retry_after(headers: Mapping[str, str]) -> Optional[float]:
    """Segundos que pide el Hub esperar (Retry-After), o None."""
    v = headers.get("Retry-After") or headers.get("retry-after")
    try:
        return max(0.0, min(_MAX_WAIT, float(v))) if v is not None else None
    except ValueError:
        return None


def backoff(attempt: int, headers: Optional[Mapping[str, str]] = None) -> float:
    """Espera antes de reintentar. Si el Hub dijo cuánto (Retry-After), EXACTAMENTE eso más un pequeño
    desfase aleatorio para que los clientes no reintenten a la vez; si no, exponencial con jitter."""
    ra = retry_after(headers) if headers is not None else None
    if ra is not None:
        return ra + random.random() * 0.25
    return min(30.0, (2 ** attempt) * 0.5) * (0.75 + random.random() / 2)


def note_response(lim: RateLimiter, headers: Mapping[str, str]) -> None:
    """Frena ANTES de chocar: si el Hub dice que no quedan peticiones base, espera su reinicio."""
    try:
        remaining = headers.get("X-RateLimit-Remaining-Requests")
        if remaining is not None and float(remaining) <= 0:
            reset = parse_duration(headers.get("X-RateLimit-Reset-Requests"))
            if reset:
                lim.penalize(reset)
    except ValueError:
        pass
