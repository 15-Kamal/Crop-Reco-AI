"""Knowledge base for retrieval-augmented generation (RAG).

Documents come from two places:
  1. crop profiles computed from the training data (so they always match the models), and
  2. short curated agronomy notes below (general guidance, deliberately hedged).

Retrieval is fully offline by default (TF-IDF). Set OPENAI_API_KEY (or EMBEDDINGS_PROVIDER=openai)
to use embeddings + LangChain's InMemoryVectorStore instead.
"""
from __future__ import annotations

import logging
from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict
from sklearn.feature_extraction.text import TfidfVectorizer

from app.config import Settings
from app.core.constants import FEATURES, UNITS

log = logging.getLogger(__name__)

CROP_NOTES = {
    "rice": "Staple cereal grown in warm, humid conditions with abundant water; thrives in flooded or well-puddled fields and responds strongly to nitrogen.",
    "maize": "Warm-season cereal needing well-drained fertile soil; heavy nitrogen feeder and sensitive to waterlogging and drought at flowering.",
    "chickpea": "Cool-season, drought-tolerant legume suited to drier climates and well-drained soils; fixes its own nitrogen, so excess N is unnecessary; avoid waterlogging.",
    "kidneybeans": "Warm-season legume preferring moderate temperatures and well-drained, slightly acidic to neutral soil; sensitive to frost, heat stress and waterlogging.",
    "pigeonpeas": "Hardy, deep-rooted perennial legume tolerant of drought and poor soils; fixes nitrogen; does not tolerate waterlogging.",
    "mothbeans": "Very drought- and heat-tolerant legume of arid regions; suited to light sandy soils and low rainfall; poor in waterlogged soil.",
    "mungbean": "Short-duration warm-season legume; fixes nitrogen; prefers well-drained loams and is sensitive to waterlogging and cold.",
    "blackgram": "Short-duration warm and humid-season legume; fixes nitrogen; grows well on loamy soils with moderate rainfall.",
    "lentil": "Cool-season legume grown on well-drained soils in moderate-to-low rainfall areas; low nitrogen requirement thanks to fixation.",
    "pomegranate": "Drought-tolerant fruit shrub preferring hot dry summers and well-drained soil; tolerates moderate salinity; fruit cracks with irregular watering.",
    "banana": "Tropical perennial needing warmth, high humidity, steady moisture and very high potassium; sensitive to wind, frost and waterlogging.",
    "mango": "Tropical fruit tree that needs a distinct dry spell to flower; prefers deep well-drained soil; heavy rain at flowering reduces fruit set.",
    "grapes": "Perennial vine liking warm dry growing seasons and well-drained soils; high humidity raises disease pressure; responds to potassium.",
    "watermelon": "Warm-season vine requiring high temperatures, sandy well-drained loam and moderate water; sensitive to cold and to waterlogging.",
    "muskmelon": "Warm-season vine preferring sandy loam, high temperatures and dry air during ripening; excess humidity encourages fungal disease.",
    "apple": "Temperate orchard crop requiring winter chilling and cooler summers; prefers well-drained loam and slightly acidic soil.",
    "orange": "Subtropical citrus preferring mild winters, well-drained soil and regular irrigation; sensitive to frost and waterlogging.",
    "papaya": "Fast-growing tropical fruit needing warmth, regular water and excellent drainage; roots rot quickly in waterlogged soil.",
    "coconut": "Tropical palm favouring humid coastal climates, sandy or loamy soils, high rainfall and high potassium; tolerates some salinity.",
    "cotton": "Warm-season fibre crop needing a long frost-free period, deep soils and moderate rainfall; high nitrogen and potassium demand.",
    "jute": "Warm, humid-climate fibre crop needing high rainfall and fertile alluvial soil; harvested before seed set for best fibre.",
    "coffee": "Tropical perennial preferring mild temperatures, humidity, shade or high altitude, and slightly acidic, well-drained, humus-rich soil.",
}

GENERAL_NOTES = [
    ("Soil pH too low (acidic)", "Acidic soil (low pH) locks up phosphorus and some micronutrients and can cause aluminium toxicity. Liming with agricultural lime raises pH gradually; apply based on a soil test and buffer capacity, and re-test after a season."),
    ("Soil pH too high (alkaline)", "Alkaline soil (high pH) reduces availability of iron, zinc and phosphorus. Elemental sulfur, acid-forming fertilisers and organic matter help lower pH slowly; gypsum helps sodic soils. Always base amounts on a soil test."),
    ("Low nitrogen", "Low soil nitrogen causes pale, stunted growth. Options: split applications of nitrogen fertiliser, compost or manure, and crop rotation with legumes. Legumes fix their own nitrogen and rarely need much N fertiliser."),
    ("Low phosphorus", "Low phosphorus slows root growth and flowering. Apply phosphate fertiliser near the root zone, add well-rotted manure, and keep pH near neutral for best availability."),
    ("Low potassium", "Low potassium reduces drought tolerance and fruit quality. Potash fertiliser, wood ash or composted residues help; fruit crops such as banana and coconut have particularly high demand."),
    ("Excess nutrients", "Very high N, P or K is wasteful and can burn roots, pollute water and induce deficiencies of other nutrients. Skip fertiliser until levels drop, and avoid overlapping organic and mineral inputs."),
    ("Low rainfall", "Where rainfall is low, choose drought-tolerant crops, use mulch to conserve moisture, consider drip irrigation, and time sowing to the rainy window."),
    ("High rainfall waterlogging", "Where rainfall is high, ensure drainage with raised beds or ditches. Many legumes and fruit trees suffer root rot in waterlogged soil; rice, jute and coconut tolerate wetter conditions."),
    ("High humidity disease", "High humidity raises fungal and bacterial disease pressure. Use resistant varieties, wider spacing, good airflow, and scout regularly."),
    ("Temperature stress", "Heat and cold stress at flowering cause the biggest yield losses. Shift sowing dates, use shade or mulch where practical, and select varieties adapted to your temperature range."),
    ("Limits of ML recommendations", "Crop recommendation models learn from a limited dataset and cannot see local factors such as soil texture, salinity, market prices, pests, water rights or seasonality. Treat outputs as decision support and verify with a local agronomist or extension service and a lab soil test."),
]


def build_documents(profiles: dict) -> list[Document]:
    docs: list[Document] = []
    for crop, prof in profiles.items():
        bits = []
        for f in FEATURES:
            p = prof["features"][f]
            u = f" {UNITS[f]}" if UNITS[f] else ""
            bits.append(f"{f} {p['p10']:.1f}-{p['p90']:.1f}{u}")
        docs.append(Document(
            page_content=f"{crop}: typical growing conditions in the dataset (10th-90th percentile): " + "; ".join(bits) + ".",
            metadata={"source": f"dataset:{crop}", "crop": crop, "kind": "profile"}))
        if crop in CROP_NOTES:
            docs.append(Document(page_content=f"{crop}: {CROP_NOTES[crop]}",
                                 metadata={"source": f"notes:{crop}", "crop": crop, "kind": "note"}))
    for title, text in GENERAL_NOTES:
        docs.append(Document(page_content=f"{title}. {text}",
                             metadata={"source": f"guide:{title.lower().replace(' ', '-')}", "crop": None, "kind": "guide"}))
    return docs


class TfidfRetriever(BaseRetriever):
    """Small offline retriever implemented as a real LangChain BaseRetriever (works in any chain)."""
    model_config = ConfigDict(arbitrary_types_allowed=True)
    docs: list[Document]
    k: int = 4
    vectorizer: Any = None
    matrix: Any = None

    @classmethod
    def from_documents(cls, docs: list[Document], k: int = 4) -> "TfidfRetriever":
        vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        mat = vec.fit_transform([d.page_content for d in docs])
        return cls(docs=docs, k=k, vectorizer=vec, matrix=mat)

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        sims = (self.matrix @ self.vectorizer.transform([query]).T).toarray().ravel()
        order = sims.argsort()[::-1][: self.k]
        return [self.docs[i] for i in order if sims[i] > 0]


class KnowledgeBase:
    def __init__(self, profiles: dict, settings: Settings, k: int = 4):
        self.docs = build_documents(profiles)
        self.retriever: BaseRetriever = self._build_retriever(settings, k)

    def _build_retriever(self, s: Settings, k: int) -> BaseRetriever:
        want_embeddings = s.embeddings_provider == "openai" or (s.embeddings_provider == "auto" and bool(s.openai_api_key))
        if want_embeddings:
            try:
                from langchain_core.vectorstores import InMemoryVectorStore
                from langchain_openai import OpenAIEmbeddings
                store = InMemoryVectorStore.from_documents(
                    self.docs, OpenAIEmbeddings(api_key=s.openai_api_key))
                return store.as_retriever(search_kwargs={"k": k})
            except Exception as exc:
                log.warning("Embedding retriever failed (%s) -> TF-IDF", exc)
        return TfidfRetriever.from_documents(self.docs, k=k)

    def crop_docs(self, crop: str) -> list[Document]:
        return [d for d in self.docs if d.metadata.get("crop") == crop]

    def search(self, query: str) -> list[Document]:
        return self.retriever.invoke(query)

    def context_for(self, crop: str, query: str) -> list[Document]:
        """Deterministic crop docs first, then retrieved general guidance (deduplicated)."""
        seen, out = set(), []
        for d in self.crop_docs(crop) + self.search(query):
            if d.metadata["source"] not in seen:
                seen.add(d.metadata["source"])
                out.append(d)
        return out
