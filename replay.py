"""Replay a simulated uniform logging policy on held-out MovieLens ratings."""

import csv
import hashlib
import io
import math
from collections import defaultdict
from dataclasses import dataclass
from zipfile import ZipFile

import httpx
import numpy as np

SOURCE = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
LIMIT = 8_000_000


@dataclass(frozen=True)
class Rating:
    user: int
    movie: int
    rating: float
    timestamp: int


@dataclass(frozen=True)
class Context:
    user: int
    candidates: tuple[int, ...]
    logged_action: int
    reward: int


def download():
    payload = bytearray()
    with (
        httpx.Client(timeout=20, trust_env=False) as client,
        client.stream("GET", SOURCE) as response,
    ):
        response.raise_for_status()
        for chunk in response.iter_bytes():
            payload.extend(chunk)
            if len(payload) > LIMIT:
                raise ValueError("archive exceeds size limit")
    with ZipFile(io.BytesIO(payload)) as archive:
        rows = archive.getinfo("ml-latest-small/ratings.csv")
        if rows.file_size > LIMIT:
            raise ValueError("ratings file exceeds size limit")
        with archive.open(rows) as raw, io.TextIOWrapper(raw, encoding="utf-8-sig") as stream:
            data = [
                Rating(int(x["userId"]), int(x["movieId"]), float(x["rating"]), int(x["timestamp"]))
                for x in csv.DictReader(stream)
            ]
    return data, hashlib.sha256(payload).hexdigest()


def prepare(rows, seed, slate_size):
    if not 2 <= slate_size <= 10 or len(rows) < 20:
        raise ValueError("need at least 20 ratings and a slate size in 2..10")
    rows = sorted(rows, key=lambda row: (row.timestamp, row.user, row.movie))
    boundary = rows[len(rows) * 8 // 10].timestamp
    train = [row for row in rows if row.timestamp < boundary]
    groups = defaultdict(list)
    for row in rows[len(train) :]:
        groups[row.user].append(row)
    blocks = []
    known_users = {row.user for row in train}
    for user, items in sorted(groups.items()):
        if user not in known_users:
            continue
        distinct = list({row.movie: row for row in items}.values())
        for i in range(0, len(distinct) - slate_size + 1, slate_size):
            block = distinct[i : i + slate_size]
            blocks.append((max(row.timestamp for row in block), user, block))
    rng = np.random.default_rng(seed)
    stream = []
    for _, user, block in sorted(blocks, key=lambda item: item[:2]):
        logged = block[rng.integers(slate_size)]
        stream.append(
            Context(user, tuple(r.movie for r in block), logged.movie, int(logged.rating >= 4))
        )
    if not train or not stream:
        raise ValueError("no replayable warm-user slates")
    return train, stream


class Features:
    def __init__(self, train):
        self.liked_users = defaultdict(set)
        self.history = defaultdict(list)
        self.counts = defaultdict(int)
        for row in train:
            self.counts[row.movie] += 1
            if row.rating >= 4:
                self.liked_users[row.movie].add(row.user)
                self.history[row.user].append(row.movie)
        self.max_count = max(self.counts.values())

    def vectors(self, context):
        history = [self.liked_users[m] for m in self.history[context.user][-30:]]
        result = []
        for movie in context.candidates:
            users = self.liked_users[movie]
            similarity = max(
                (
                    len(users & other) / math.sqrt(len(users) * len(other))
                    for other in history
                    if users and other
                ),
                default=0,
            )
            popularity = math.log1p(self.counts[movie]) / math.log1p(self.max_count)
            result.append([1.0, popularity, similarity])
        return np.array(result)


def replay(train, stream, exploration=0.8):
    if not stream or not math.isfinite(exploration) or not 0 <= exploration <= 5:
        raise ValueError("need contexts and exploration in 0..5")
    features = Features(train)
    covariance = np.eye(3)
    rewards = np.zeros(3)
    hits = defaultdict(list)
    for context in stream:
        matrix = features.vectors(context)
        variance = np.linalg.solve(covariance, matrix.T).T
        predicted = matrix @ np.linalg.solve(covariance, rewards)
        bonus = exploration * np.sqrt(np.maximum(0, (matrix * variance).sum(axis=1)))
        choices = {
            "popularity": int(matrix[:, 1].argmax()),
            "item_collaborative": int(matrix[:, 2].argmax()),
            "linucb": int((predicted + bonus).argmax()),
        }
        for policy, index in choices.items():
            if context.candidates[index] != context.logged_action:
                continue
            hits[policy].append(context.reward)
            if policy == "linucb":
                vector = matrix[index]
                covariance += np.outer(vector, vector)
                rewards += vector * context.reward
    return {
        policy: {
            "matched": len(hits[policy]),
            "match_rate": len(hits[policy]) / len(stream),
            "mean_reward": float(np.mean(hits[policy])) if hits[policy] else None,
        }
        for policy in ("popularity", "item_collaborative", "linucb")
    }
