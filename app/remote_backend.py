"""Backend remoto de api_embed: embeddings y rerank por una API compatible con OpenAI.

Pensado para el IONOS AI Model Hub (bge-m3 para vectores, Qwen3-VL-Reranker para
rerank), pero vale para cualquier servidor que hable `POST {base}/embeddings` y
`POST {base}/rerank`. Se activa con ``EMBED_BACKEND=remote``; el valor por defecto
(``local``) sigue cargando los modelos en esta máquina y no importa nada de aquí.

Configuración (entorno):
  EMBED_REMOTE_BASE_URL     p. ej. https://openai.inference.de-txl.ionos.com/v1
  EMBED_REMOTE_API_KEY      token del proveedor
  EMBED_REMOTE_MODEL        modelo de embeddings (bge-m3)
  RERANK_REMOTE_MODEL       modelo de rerank
  EMBED_DIM                 dimensión esperada, 1024: las columnas son vector(1024)
  EMBED_REMOTE_BATCH        textos por petición (32)
  EMBED_REMOTE_CONCURRENCY  peticiones simultáneas al proveedor, en todo el proceso (4)
  EMBED_REMOTE_TIMEOUT      segundos por petición (60)
  EMBED_REMOTE_RETRIES      reintentos ante 429/5xx/timeout (5)
  EMBED_REMOTE_MAX_CHARS    tope de caracteres por texto a vectorizar (24000)
  RERANK_REMOTE_MAX_CHARS   tope de caracteres por pasaje a puntuar (6000)

No se aplican los prefijos «query: » / «passage: »: son una convención de e5 y bge-m3
no los usa; si llegan (el cliente los pone él mismo o vienen de ``kind``) se quitan.
"""
from __future__ import annotations

import asyncio
import logging
import os
import random
from typing import List, Optional, Tuple

import httpx

from app import hub_ratelimit as rl

logger = logging.getLogger(__name__)

_E5_PREFIXES = ("query: ", "passage: ")
_RETRY_STATUS = rl.RETRY_STATUS   # incluye 529 (sobrecarga de la plataforma)


class RemoteBackendError(Exception):
    """Fallo del proveedor remoto. `status` es el HTTP que debe devolver api_embed."""

    def __init__(self, message: str, status: int = 502):
        super().__init__(message)
        self.status = status


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, "") or default)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, "") or default)
    except ValueError:
        return default


def strip_e5_prefix(text: str) -> str:
    for p in _E5_PREFIXES:
        if text.startswith(p):
            return text[len(p):]
    return text


class RemoteBackend:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        embed_model: str,
        rerank_model: str,
        *,
        dim: int = 1024,
        batch: int = 32,
        concurrency: int = 4,
        timeout: float = 60.0,
        retries: int = 5,
        embed_max_chars: int = 24000,
        rerank_max_chars: int = 6000,
        transport: Optional[httpx.AsyncBaseTransport] = None,
        sleep=asyncio.sleep,
        rate: float = 0.0,   # peticiones/s por modelo y proceso; 0 = sin límite (from_env pone 2)
        burst: int = 4,
    ):
        if not base_url or not api_key:
            raise RuntimeError(
                "EMBED_BACKEND=remote necesita EMBED_REMOTE_BASE_URL y EMBED_REMOTE_API_KEY"
            )
        if not embed_model:
            raise RuntimeError("EMBED_BACKEND=remote necesita EMBED_REMOTE_MODEL")
        self.base_url = base_url.rstrip("/")
        self.embed_model = embed_model
        self.rerank_model = rerank_model
        self.dim = dim
        self.batch = max(1, batch)
        self.retries = max(0, retries)
        self.embed_max_chars = max(1, embed_max_chars)
        self.rerank_max_chars = max(1, rerank_max_chars)
        self._concurrency = max(1, concurrency)
        self._sem: Optional[asyncio.Semaphore] = None  # se crea en el bucle que lo usa
        self._sleep = sleep
        self._rate = rate
        self._burst = burst
        self._http = httpx.AsyncClient(
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            timeout=timeout,
            transport=transport,
        )

    @classmethod
    def from_env(cls) -> "RemoteBackend":
        return cls(
            base_url=os.getenv("EMBED_REMOTE_BASE_URL", ""),
            api_key=os.getenv("EMBED_REMOTE_API_KEY", ""),
            embed_model=os.getenv("EMBED_REMOTE_MODEL", ""),
            rerank_model=os.getenv("RERANK_REMOTE_MODEL", ""),
            dim=_env_int("EMBED_DIM", 1024),
            batch=_env_int("EMBED_REMOTE_BATCH", 32),
            concurrency=_env_int("EMBED_REMOTE_CONCURRENCY", 4),
            timeout=_env_float("EMBED_REMOTE_TIMEOUT", 60.0),
            retries=_env_int("EMBED_REMOTE_RETRIES", 5),
            embed_max_chars=_env_int("EMBED_REMOTE_MAX_CHARS", 24000),
            rerank_max_chars=_env_int("RERANK_REMOTE_MAX_CHARS", 6000),
            rate=_env_float("EMBED_REMOTE_RATE", 2.0),
            burst=_env_int("EMBED_REMOTE_BURST", 4),
        )

    async def aclose(self) -> None:
        await self._http.aclose()

    # ── HTTP con reintentos ────────────────────────────────────────────────
    async def _post(self, path: str, payload: dict) -> dict:
        if self._sem is None:
            self._sem = asyncio.Semaphore(self._concurrency)
        url = f"{self.base_url}{path}"
        last = ""
        lim = rl.limiter_for(str(payload.get("model", "")), self._rate, self._burst)
        for intento in range(self.retries + 1):
            espera = None
            await lim.acquire()   # tasa por modelo (IONOS: 5/s por contrato y modelo)
            try:
                async with self._sem:
                    resp = await self._http.post(url, json=payload)
                if resp.status_code < 400:
                    rl.note_response(lim, resp.headers)
                    return resp.json()
                last = f"HTTP {resp.status_code}: {resp.text[:200]}"
                if resp.status_code not in _RETRY_STATUS:
                    # 4xx de verdad (clave mala, modelo inexistente, entrada inválida): no se reintenta
                    # entrada inválida del llamante -> 400; clave/modelo/ruta mal -> 502 (es nuestro)
                    estado = 400 if resp.status_code in (400, 413, 422) else 502
                    raise RemoteBackendError(f"el proveedor rechazó {path}: {last}", estado)
                espera = rl.retry_after(resp.headers)
                if resp.status_code in (429, 529):
                    lim.penalize(espera if espera is not None else 1.0)   # todo el proceso espera
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last = f"{type(exc).__name__}: {exc}"
            if intento >= self.retries:
                break
            if espera is None:
                espera = min(0.5 * (2 ** intento), 20.0) * (0.5 + random.random())
            logger.warning("remote %s: %s; reintento %d/%d en %.1fs",
                           path, last, intento + 1, self.retries, espera)
            await self._sleep(espera)
        status = 429 if last.startswith("HTTP 429") else 502
        raise RemoteBackendError(f"el proveedor no respondió en {path} tras reintentar: {last}", status)

    # ── Embeddings ─────────────────────────────────────────────────────────
    async def embed(self, texts: List[str]) -> Tuple[List[List[float]], List[bool]]:
        """Devuelve (vectores, truncados) alineados con `texts`."""
        limpios: List[str] = []
        truncados: List[bool] = []
        for t in texts:
            t = strip_e5_prefix(t or "")
            largo = len(t) > self.embed_max_chars
            truncados.append(largo)
            limpios.append((t[: self.embed_max_chars] if largo else t) or " ")
        lotes = [limpios[i:i + self.batch] for i in range(0, len(limpios), self.batch)]
        partes = await asyncio.gather(*(self._embed_lote(l) for l in lotes))
        vectores = [v for parte in partes for v in parte]
        if len(vectores) != len(texts):
            raise RemoteBackendError(
                f"el proveedor devolvió {len(vectores)} vectores para {len(texts)} textos"
            )
        return vectores, truncados

    async def _embed_lote(self, lote: List[str]) -> List[List[float]]:
        data = await self._post("/embeddings", {"model": self.embed_model, "input": lote})
        filas = data.get("data") or []
        try:
            filas = sorted(filas, key=lambda f: int(f["index"]))
            vectores = [[float(x) for x in f["embedding"]] for f in filas]
        except (KeyError, TypeError, ValueError) as exc:
            raise RemoteBackendError(f"respuesta de embeddings ilegible: {exc}") from exc
        if len(vectores) != len(lote):
            raise RemoteBackendError(
                f"el proveedor devolvió {len(vectores)} vectores para {len(lote)} textos"
            )
        for v in vectores:
            if len(v) != self.dim:
                # Un vector de otra dimensión rompería la inserción en vector(%d) o, peor,
                # mezclaría espacios vectoriales distintos en la misma base.
                raise RemoteBackendError(
                    f"el modelo {self.embed_model} devolvió {len(v)} dimensiones; se esperaban {self.dim}"
                )
        return vectores

    # ── Rerank ─────────────────────────────────────────────────────────────
    async def rerank(self, query: str, passages: List[str]) -> List[float]:
        """Una puntuación por pasaje, en el orden de `passages` (mayor = más relevante)."""
        if not self.rerank_model:
            raise RemoteBackendError("falta RERANK_REMOTE_MODEL", 503)
        docs = [((p or "")[: self.rerank_max_chars]) or " " for p in passages]
        data = await self._post(
            "/rerank", {"model": self.rerank_model, "query": query, "documents": docs}
        )
        scores = [0.0] * len(docs)
        try:
            for r in data.get("results") or []:
                scores[int(r["index"])] = float(r["relevance_score"])
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            raise RemoteBackendError(f"respuesta de rerank ilegible: {exc}") from exc
        return scores
