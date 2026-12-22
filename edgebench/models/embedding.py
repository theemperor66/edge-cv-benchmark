"""
Text embedding model wrapper using FastEmbed.
"""

import time
from typing import List, Optional, Union
import numpy as np

try:
    from fastembed import TextEmbedding
    FASTEMBED_AVAILABLE = True
except ImportError:
    FASTEMBED_AVAILABLE = False


class TextEmbedder:
    """
    Wrapper for lightweight text embedding models.
    Defaults to 'BAAI/bge-small-en-v1.5' (384 dimensions).
    """
    
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", cache_dir: Optional[str] = None):
        if not FASTEMBED_AVAILABLE:
            raise RuntimeError("fastembed not installed. Please install with: pip install fastembed")
            
        self.model_name = model_name
        print(f"Loading embedding model: {model_name}...")
        t0 = time.time()
        self.model = TextEmbedding(model_name=model_name, cache_dir=cache_dir)
        print(f"Model loaded in {time.time() - t0:.2f}s")
        
    def embed(self, texts: Union[str, List[str]], normalize: bool = True) -> List[np.ndarray]:
        """
        Generate embeddings for a list of texts.
        
        Args:
            texts: Single string or list of strings.
            normalize: Whether to normalize embeddings (FastEmbed usually does this).
            
        Returns:
            List of numpy arrays (vectors).
        """
        if isinstance(texts, str):
            texts = [texts]
            
        # fastembed returns a generator of numpy arrays
        embeddings = list(self.model.embed(texts))
        
        # FastEmbed BGE models are normalized by default usually, but we can enforce if needed.
        # But for benchmarking we usually take what we get.
        
        return embeddings
        
    def embed_queries(self, queries: List[str]) -> List[np.ndarray]:
        """Alias for embed (symmetric models often use same for docs and queries)."""
        return self.embed(queries)

    @property
    def embedding_dim(self) -> int:
        """Return embedding dimension (e.g. 384)."""
        # FastEmbed doesn't expose this directly on the instance easily without embedding something
        # hardcode known models or embed a dummy
        if "bge-small" in self.model_name or "all-MiniLM" in self.model_name:
            return 384
        if "bge-base" in self.model_name:
            return 768
        # Fallback check
        dummy = list(self.model.embed(["test"]))[0]
        return len(dummy)
