"""Shared fixtures: a tiny index built with a deterministic hashing embedder (no model downloads)."""

from __future__ import annotations

import hashlib
import re

import numpy as np
import pytest

from src.index import build_index
from src.ingest import chunk_document
from src.retriever import Retriever

DOCS = {
    "concepts/workloads/pods": (
        "Pods",
        "Pods are the smallest deployable units of computing that you can create and manage in Kubernetes. "
        "A Pod is a group of one or more containers with shared storage and network resources.",
    ),
    "concepts/workloads/controllers/deployment": (
        "Deployments",
        "A Deployment provides declarative updates for Pods and ReplicaSets. You describe a desired state "
        "and the Deployment controller changes the actual state to the desired state at a controlled rate.",
    ),
    "concepts/services-networking/service": (
        "Service",
        "A Service is a method for exposing a network application that is running as one or more Pods. "
        "The ClusterIP type exposes the Service on an internal IP in the cluster.",
    ),
    "concepts/storage/persistent-volumes": (
        "Persistent Volumes",
        "A PersistentVolume is a piece of storage in the cluster that has been provisioned by an "
        "administrator or dynamically provisioned using Storage Classes.",
    ),
    "tasks/configure-pod-container/configure-liveness-readiness-startup-probes": (
        "Configure Liveness, Readiness and Startup Probes",
        "The kubelet uses liveness probes to know when to restart a container. An HTTP GET liveness probe "
        "sends a request to the server running in the container; any code from 200 to 399 means success.",
    ),
    "concepts/configuration/configmap": (
        "ConfigMaps",
        "A ConfigMap is an API object used to store non-confidential data in key-value pairs. Pods can "
        "consume ConfigMaps as environment variables, command-line arguments or configuration files.",
    ),
}


def hash_embedder(texts: list[str], dim: int = 128) -> np.ndarray:
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for row, text in enumerate(texts):
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            out[row, int(hashlib.md5(tok.encode()).hexdigest(), 16) % dim] += 1.0
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.clip(norms, 1e-9, None)


def overlap_reranker(query: str, passages: list[str]) -> list[float]:
    q = set(re.findall(r"[a-z0-9]+", query.lower()))
    return [len(q & set(re.findall(r"[a-z0-9]+", p.lower()))) / max(1, len(q)) for p in passages]


@pytest.fixture(scope="session")
def tiny_chunks() -> list[dict]:
    chunks = []
    for doc_id, (title, body) in DOCS.items():
        chunks.extend(c.__dict__ for c in chunk_document(doc_id, title, body))
    return chunks


@pytest.fixture(scope="session")
def tiny_retriever(tmp_path_factory, tiny_chunks) -> Retriever:
    index_dir = tmp_path_factory.mktemp("index")
    build_index(chunks=tiny_chunks, index_dir=index_dir, embedder=hash_embedder)
    return Retriever(index_dir=index_dir, embedder=hash_embedder, reranker=overlap_reranker)
