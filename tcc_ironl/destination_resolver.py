"""Map a spoken named destination to the configuration in ``config.yaml``.

:meth:`DestinationResolver.resolve` returns ``(slug, how)``, e.g. ``("kitchen", "exact")``, or ``(None, "not_found")``.
"""

import os
import re
from typing import Any, Dict, Optional, Tuple, Union

import yaml
from rapidfuzz import fuzz, process

from ._log import logwarn

DEFAULT_EMBEDDING_MODEL = "paraphrase-MiniLM-L6-v2"


class DestinationResolver:
    _strip_punct = re.compile(r"[’'`]")
    _stop_words = re.compile(r"\b(the|room|office|area|space|building)\b", re.I)

    def _norm(self, txt: str) -> str:
        txt = self._strip_punct.sub("", txt.lower())
        txt = self._stop_words.sub(" ", txt)
        return re.sub(r"\s+", " ", txt).strip()

    def __init__(
        self,
        source: Union[str, "os.PathLike[str]", Dict[str, Any]],
        fuzzy_cut: float = 80,
        embed_cut: float = 0.55,
        use_embeddings: bool = True,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    ):
        """``source`` is a path to a config YAML with a ``destinations:`` block,
        or that block itself as a dictionary."""
        if isinstance(source, dict):
            dest_raw = source.get("destinations", source)
        else:
            with open(os.fspath(source), encoding="utf-8") as f:
                dest_raw = (yaml.safe_load(f) or {}).get("destinations") or {}
        self.raw: Dict[str, Any] = dest_raw
        self.coords: Dict[str, Any] = {}
        self.alias_map: Dict[str, str] = {}
        for key, info in dest_raw.items():
            self.coords[key] = info["coords"]
            for alias in list(info.get("aliases", [])) + [info.get("display_name", key), key]:
                self.alias_map[self._norm(alias)] = key
        self._all_aliases = sorted(self.alias_map)
        self._fuzzy_cut = fuzzy_cut
        self._embed_cut = embed_cut

        self._model = None
        self._alias_emb = None
        if use_embeddings and self._all_aliases:
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore
            except ImportError:
                logwarn("sentence-transformers is not installed; destination matching uses "
                        "exact and fuzzy matching only (pip install tcc-ironl[embeddings]).")
            else:
                self._model = SentenceTransformer(embedding_model, device="cpu")
                self._alias_emb = self._model.encode(self._all_aliases, normalize_embeddings=True)

    @property
    def uses_embeddings(self) -> bool:
        return self._model is not None

    def resolve(self, user_phrase: str) -> Tuple[Optional[str], str]:
        """Return ``(slug, how)`` or ``(None, "not_found")``."""
        q = self._norm(user_phrase)
        if not q or not self._all_aliases:
            return None, "not_found"

        if q in self.alias_map:
            return self.alias_map[q], "exact"

        cand, score, _ = process.extractOne(q, self._all_aliases, scorer=fuzz.token_sort_ratio)
        if score >= self._fuzzy_cut:
            return self.alias_map[cand], f"fuzzy:{score:.0f}"

        if self._model is not None:
            from sentence_transformers import util  # type: ignore

            q_emb = self._model.encode(q, normalize_embeddings=True)
            sims = util.cos_sim(q_emb, self._alias_emb)[0].cpu().numpy()
            best = int(sims.argmax())
            if sims[best] >= self._embed_cut:
                return self.alias_map[self._all_aliases[best]], f"embed:{sims[best]:.2f}"
        return None, "not_found"
