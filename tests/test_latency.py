import threading
import time
import unittest
from unittest.mock import patch

from recommend_llm import (
    HeuristicSimilarityScorer,
    ParallelSimilarityScorer,
    SimilarityScore,
    recommend_similar_places_with_scorer,
)
from recommendation_api.latency import BackgroundCache


class BackgroundCacheTest(unittest.TestCase):
    def test_slow_call_times_out_then_fills_cache(self) -> None:
        cache = BackgroundCache("test")
        release = threading.Event()
        calls: list[int] = []

        def slow() -> str:
            calls.append(1)
            release.wait(5)
            return "value"

        for _ in range(2):  # 진행 중인 같은 요청은 다시 호출하지 않는다.
            with self.assertRaises(TimeoutError):
                cache.get("key", slow, 0.02)
        release.set()
        self.assertEqual(cache.get("key", slow, 2), "value")
        self.assertEqual(cache.get("key", slow, 0), "value")
        self.assertEqual(len(calls), 1)

    def test_failure_is_not_cached(self) -> None:
        cache = BackgroundCache("test")

        def fail() -> str:
            raise RuntimeError("boom")

        with self.assertRaises(RuntimeError):
            cache.get("key", fail, 2)
        self.assertEqual(cache.get("key", lambda: "ok", 2), "ok")

    def test_expired_value_is_recomputed(self) -> None:
        cache = BackgroundCache("test", ttl_seconds=0.01)
        self.assertEqual(cache.get("key", lambda: 1, 2), 1)
        time.sleep(0.03)
        self.assertEqual(cache.get("key", lambda: 2, 2), 2)

    def test_rejects_new_work_when_backlogged(self) -> None:
        cache = BackgroundCache("test", max_workers=1, max_pending=1)
        release = threading.Event()
        self.addCleanup(release.set)
        with self.assertRaises(TimeoutError):
            cache.get("a", lambda: release.wait(5), 0.01)
        with self.assertRaisesRegex(TimeoutError, "too many"):
            cache.get("b", lambda: 1, 1)


class ParallelSimilarityScorerTest(unittest.TestCase):
    def test_scores_candidates_concurrently_and_fills_only_failures(self) -> None:
        barrier = threading.Barrier(3, timeout=5)

        class FakeScorer:
            model = f"fake-{id(barrier)}"
            fallback = HeuristicSimilarityScorer()

            def score_candidates(self, current, candidates):
                barrier.wait()  # 세 호출이 동시에 진행되지 않으면 실패한다.
                (candidate,) = candidates
                if candidate["id"] == 3:
                    raise RuntimeError("boom")
                return {
                    str(candidate["id"]): SimilarityScore(
                        score=0.9, reason="쉬기 좋은 장소", source="openai"
                    )
                }

        places = [
            {"id": i, "name": f"장소{i}", "tags": ["카페"], "distance_m": 10}
            for i in range(4)
        ]
        scores = ParallelSimilarityScorer(FakeScorer()).score_candidates(
            places[0], places[1:]
        )
        self.assertEqual(
            {key: value.source for key, value in scores.items()},
            {"1": "openai", "2": "openai", "3": "heuristic_fallback"},
        )

    def test_does_not_wait_for_a_straggler_once_enough_are_scored(self) -> None:
        release = threading.Event()
        self.addCleanup(release.set)

        class FakeScorer:
            model = f"fake-{id(release)}"
            fallback = HeuristicSimilarityScorer()

            def score_candidates(self, current, candidates):
                (candidate,) = candidates
                if candidate["id"] == 6:
                    release.wait(5)
                return {
                    str(candidate["id"]): SimilarityScore(
                        score=0.9, reason="쉬기 좋은 장소", source="openai"
                    )
                }

        places = [
            {"id": i, "name": f"장소{i}", "tags": ["카페"], "distance_m": 10}
            for i in range(7)
        ]
        started_at = time.monotonic()
        with patch.dict("os.environ", {"LLM_SOFT_WAIT_SECONDS": "0.05"}):
            rows = recommend_similar_places_with_scorer(
                places[0], places[1:], ParallelSimilarityScorer(FakeScorer())
            )
        self.assertLess(time.monotonic() - started_at, 2)
        self.assertEqual({row["place_id"] for row in rows}, {1, 2, 3, 4, 5})
        self.assertEqual({row["similarity_source"] for row in rows}, {"openai"})


if __name__ == "__main__":
    unittest.main()
