"""Role clustering module for grouping speaker segments"""

import numpy as np
from typing import List, Optional, Tuple
from pathlib import Path

from sklearn.cluster import AgglomerativeClustering, KMeans, DBSCAN
from sklearn.metrics.pairwise import cosine_similarity
from loguru import logger

from ..config import RoleClusteringConfig
from ..types import DiarizationResult, Speaker, Segment


class RoleClusterer:
    """Cluster speaker segments into distinct roles"""
    
    def __init__(self, config: RoleClusteringConfig):
        self.config = config
    
    def cluster(
        self,
        diarization_result: DiarizationResult,
        embeddings: Optional[List[Tuple[str, np.ndarray]]] = None
    ) -> DiarizationResult:
        """
        Cluster speaker segments into distinct roles.
        
        Args:
            diarization_result: Diarization result with speaker segments
            embeddings: Optional speaker embeddings for clustering
            
        Returns:
            Updated DiarizationResult with clustered speakers
        """
        segments = diarization_result.segments
        speakers = diarization_result.speakers
        
        if len(speakers) <= 1:
            logger.info("Only one speaker detected, skipping clustering")
            return diarization_result
        
        logger.info(f"Clustering {len(speakers)} speakers into roles")
        
        # Get embeddings matrix for clustering
        if embeddings is None:
            embeddings = self._extract_dummy_embeddings(segments)
        
        embedding_matrix = np.array([emb for _, emb in embeddings])
        
        # Perform clustering
        if self.config.num_speakers:
            n_clusters = self.config.num_speakers
        else:
            n_clusters = self._estimate_num_clusters(embedding_matrix)
        
        logger.info(f"Using {n_clusters} clusters")
        
        # Choose clustering method
        if self.config.method == "kmeans":
            clusterer = KMeans(n_clusters=n_clusters, random_state=42)
        elif self.config.method == "agglomerative":
            clusterer = AgglomerativeClustering(
                n_clusters=n_clusters,
                metric="cosine",
                linkage="average"
            )
        elif self.config.method == "dbscan":
            clusterer = DBSCAN(
                eps=1 - self.config.similarity_threshold,
                min_samples=1,
                metric="cosine"
            )
        else:
            raise ValueError(f"Unknown clustering method: {self.config.method}")
        
        # Fit and predict
        labels = clusterer.fit_predict(embedding_matrix)
        
        # Create new speaker objects with clustered roles
        new_speakers = []
        for cluster_id in range(max(labels) + 1):
            speaker_segments = [
                segments[i] for i in range(len(segments))
                if labels[i] == cluster_id
            ]
            
            speaker = Speaker(
                speaker_id=cluster_id,
                name=f"Speaker_{cluster_id + 1}",
                segments=speaker_segments,
                embedding=embedding_matrix[labels == cluster_id].mean(axis=0).tolist()
            )
            new_speakers.append(speaker)
            
            # Update segment speaker_id
            for seg in speaker_segments:
                seg.speaker_id = cluster_id
                seg.speaker = speaker.name
        
        # Update diarization result
        diarization_result.speakers = new_speakers
        diarization_result.segments = segments
        
        logger.info(f"Clustering complete: {len(new_speakers)} unique roles identified")
        
        return diarization_result
    
    def _extract_dummy_embeddings(
        self,
        segments: List[Segment]
    ) -> List[Tuple[str, np.ndarray]]:
        """Extract dummy embeddings based on segment timing"""
        embeddings = []
        for seg in segments:
            # Create embedding based on timing (placeholder)
            # In practice, use actual speaker embeddings from diarization
            emb = np.random.randn(512).astype(np.float32)
            emb = emb / np.linalg.norm(emb)
            embeddings.append((seg.speaker, emb))
        return embeddings
    
    def _estimate_num_clusters(self, embedding_matrix: np.ndarray) -> int:
        """Estimate optimal number of clusters"""
        n_samples = len(embedding_matrix)
        
        if n_samples <= 2:
            return n_samples
        
        # Use simple heuristics
        # In practice, use silhouette score or elbow method
        return min(n_samples, 4)  # Default to max 4 speakers
    
    def merge_similar_speakers(
        self,
        speakers: List[Speaker],
        similarity_threshold: Optional[float] = None
    ) -> List[Speaker]:
        """
        Merge speakers with high similarity.
        
        Args:
            speakers: List of speakers
            similarity_threshold: Threshold for merging
            
        Returns:
            List of merged speakers
        """
        similarity_threshold = similarity_threshold or self.config.similarity_threshold
        
        if len(speakers) <= 1:
            return speakers
        
        # Calculate similarity matrix
        embeddings = np.array([
            sp.embedding if sp.embedding is not None else np.zeros(512)
            for sp in speakers
        ])
        
        # Handle case where embeddings are None
        if embeddings.size == 0:
            return speakers
        
        similarities = cosine_similarity(embeddings)
        
        # Find similar pairs
        to_merge = []
        for i in range(len(speakers)):
            for j in range(i + 1, len(speakers)):
                if similarities[i, j] > similarity_threshold:
                    to_merge.append((i, j))
        
        # Merge (simplified implementation)
        # In practice, implement proper merging logic
        logger.info(f"Found {len(to_merge)} speaker pairs to merge")
        
        return speakers
