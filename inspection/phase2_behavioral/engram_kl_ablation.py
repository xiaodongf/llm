#!/usr/bin/env python3
"""Experiment 2.1: Exact full-vocabulary Engram precision & ablation study.

Holds the core 35B MoE weights fixed (UD-IQ4_XS) and swaps ONLY the Layer-1 (1-indexed Layer-2)
20.5B Per-Layer N-gram Embedding (Engram) table via `llama-perplexity --ple`:
  1. engram-BF16   (40.96 GB, 0.0000 RMSE — exact full-vocab baseline via --kl-divergence-base)
  2. engram-Q8_0   (21.76 GB, 0.0053 RMSE)
  3. engram-IQ4_NL (11.52 GB, 0.0758 RMSE)
  4. engram-ZERO   (sparse zeroed GGUF — extreme lower-bound OOD ablation; Phase 3 adds mean-ablation)

Measures across 4 domain corpora (python_cpp_code, factual_entities, math_reasoning, natural_prose):
  - Exact perplexity (PPL) and delta-PPL
  - Exact full-vocabulary Mean KL Divergence (KLD), 99th-pct/Max KLD, and Top-1 agreement (same top-p)
  - Plus a 20-question downstream QA accuracy probe (factual + coding + math) via llama-server.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from rich.console import Console
from rich.table import Table

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))
from scripts.make_zero_engram import make_zero_engram  # noqa: E402

console = Console()
VAULT = Path(os.environ.get("MODEL_VAULT", "/mnt/data2/llm-store"))
LLAMA_DIR = VAULT / "bin" / "llama-cpp"
CUDART_DIR = VAULT / "bin" / "cudart"
GGUF_DIR = VAULT / "gguf" / "qwen4-35b-a3b"
EVAL_DIR = VAULT / "eval_logs"
CORPORA_DIR = EVAL_DIR / "corpora"
TMP_KLD_DIR = VAULT / "tmp" / "engram_kld"
SERVER_PORT = 18082


def build_domain_corpora() -> dict[str, Path]:
    """Create 4 deterministic, domain-pure evaluation corpora (~2,200+ tokens each)."""
    CORPORA_DIR.mkdir(parents=True, exist_ok=True)

    python_cpp_code = '''
# Module 1: Lock-free ring buffer and LRU cache utilities in Python and C++20
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Generic, Hashable, Iterator, Optional, TypeVar
import heapq
import math
import threading

K = TypeVar("K", bound=Hashable)
V = TypeVar("V")

@dataclass(slots=True)
class CacheNode(Generic[K, V]):
    key: K
    value: V
    prev: Optional["CacheNode[K, V]"] = None
    next: Optional["CacheNode[K, V]"] = None

class ThreadSafeLRUCache(Generic[K, V]):
    """O(1) bounded LRU cache backed by a doubly linked list and hash map."""

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError(f"capacity must be positive, got {capacity}")
        self._capacity = capacity
        self._map: dict[K, CacheNode[K, V]] = {}
        self._lock = threading.RLock()
        self._head: CacheNode[K, V] = CacheNode(None, None)  # type: ignore[arg-type]
        self._tail: CacheNode[K, V] = CacheNode(None, None)  # type: ignore[arg-type]
        self._head.next = self._tail
        self._tail.prev = self._head

    def _unlink(self, node: CacheNode[K, V]) -> None:
        assert node.prev is not None and node.next is not None
        node.prev.next = node.next
        node.next.prev = node.prev

    def _insert_front(self, node: CacheNode[K, V]) -> None:
        first = self._head.next
        assert first is not None
        node.prev = self._head
        node.next = first
        self._head.next = node
        first.prev = node

    def get(self, key: K, default: Optional[V] = None) -> Optional[V]:
        with self._lock:
            node = self._map.get(key)
            if node is None:
                return default
            self._unlink(node)
            self._insert_front(node)
            return node.value

    def put(self, key: K, value: V) -> Optional[tuple[K, V]]:
        evicted: Optional[tuple[K, V]] = None
        with self._lock:
            existing = self._map.get(key)
            if existing is not None:
                existing.value = value
                self._unlink(existing)
                self._insert_front(existing)
                return None
            if len(self._map) >= self._capacity:
                lru = self._tail.prev
                assert lru is not None and lru is not self._head
                self._unlink(lru)
                del self._map[lru.key]
                evicted = (lru.key, lru.value)
            node = CacheNode(key=key, value=value)
            self._insert_front(node)
            self._map[key] = node
            return evicted

def dijkstra_shortest_paths(
    adj: dict[int, list[tuple[int, float]]], source: int
) -> tuple[dict[int, float], dict[int, int]]:
    dist: dict[int, float] = {source: 0.0}
    parent: dict[int, int] = {}
    pq: list[tuple[float, int]] = [(0.0, source)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist.get(u, math.inf):
            continue
        for v, w in adj.get(u, ()):
            if w < 0:
                raise ValueError("Dijkstra requires non-negative edge weights")
            nd = d + w
            if nd < dist.get(v, math.inf):
                dist[v] = nd
                parent[v] = u
                heapq.heappush(pq, (nd, v))
    return dist, parent

class FenwickTree:
    """Binary Indexed Tree supporting O(log n) point updates and prefix sums."""
    def __init__(self, n: int) -> None:
        self.n = n
        self.tree = [0] * (n + 1)

    def add(self, idx: int, delta: int) -> None:
        i = idx + 1
        while i <= self.n:
            self.tree[i] += delta
            i += i & -i

    def prefix_sum(self, idx: int) -> int:
        s = 0
        i = idx + 1
        while i > 0:
            s += self.tree[i]
            i -= i & -i
        return s

    def range_sum(self, left: int, right: int) -> int:
        if left > right:
            return 0
        return self.prefix_sum(right) - (self.prefix_sum(left - 1) if left > 0 else 0)

/* C++20 single-producer single-consumer lock-free ring buffer */
#include <atomic>
#include <array>
#include <cstddef>
#include <optional>
#include <vector>
#include <algorithm>

template <typename T, std::size_t Capacity>
class SpscRingBuffer {
    static_assert((Capacity & (Capacity - 1)) == 0, "Capacity must be a power of two");
public:
    bool try_push(const T& item) noexcept {
        const auto head = head_.load(std::memory_order_relaxed);
        const auto next = (head + 1) & (Capacity - 1);
        if (next == tail_.load(std::memory_order_acquire)) {
            return false;
        }
        buffer_[head] = item;
        head_.store(next, std::memory_order_release);
        return true;
    }

    std::optional<T> try_pop() noexcept {
        const auto tail = tail_.load(std::memory_order_relaxed);
        if (tail == head_.load(std::memory_order_acquire)) {
            return std::nullopt;
        }
        T item = buffer_[tail];
        tail_.store((tail + 1) & (Capacity - 1), std::memory_order_release);
        return item;
    }
private:
    alignas(64) std::atomic<std::size_t> head_{0};
    alignas(64) std::atomic<std::size_t> tail_{0};
    std::array<T, Capacity> buffer_{};
};

-- SQL window query: rolling 7-day active user retention and cohort revenue
WITH daily_events AS (
    SELECT
        user_id,
        DATE_TRUNC('day', event_ts) AS event_day,
        SUM(amount_cents) AS revenue_cents
    FROM analytics.checkout_events
    WHERE status = 'settled'
      AND event_ts >= TIMESTAMP '2026-01-01 00:00:00'
    GROUP BY 1, 2
),
first_seen AS (
    SELECT user_id, MIN(event_day) AS cohort_day
    FROM daily_events
    GROUP BY 1
)
SELECT
    f.cohort_day,
    d.event_day,
    COUNT(DISTINCT d.user_id) AS active_users,
    SUM(d.revenue_cents) / 100.0 AS revenue_usd,
    AVG(SUM(d.revenue_cents) / 100.0) OVER (
        PARTITION BY f.cohort_day
        ORDER BY d.event_day
        ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
    ) AS rolling_7d_revenue_usd
FROM daily_events d
JOIN first_seen f ON d.user_id = f.user_id
GROUP BY 1, 2
ORDER BY 1, 2;
'''

    factual_entities = '''
Encyclopedic Reference Compendium: Geography, Science, History, and Computing Standards.

1. World Capitals, Rivers, and Mountain Systems:
The capital of Kazakhstan is Astana, situated on the Ishim River in the north-central steppe.
The capital of Australia is Canberra, a planned city designed by Walter Burley Griffin and Marion Mahony Griffin, located within the Australian Capital Territory between Sydney and Melbourne.
The Danube River originates in the Black Forest of Germany, flows through ten countries including Austria (Vienna), Slovakia (Bratislava), Hungary (Budapest), and Serbia (Belgrade), and empties into the Black Sea via the Danube Delta in Romania and Ukraine.
Mount Kilimanjaro, a dormant stratovolcano in northeastern Tanzania with three cones (Kibo, Mawenzi, and Shira), reaches 5,895 meters above sea level, making it the highest peak in Africa.
Lake Baikal in southern Siberia, Russia, is the world's deepest freshwater lake at 1,642 meters and contains roughly twenty percent of Earth's unfrozen surface fresh water.
The Strait of Malacca separates the Malay Peninsula from the Indonesian island of Sumatra and connects the Andaman Sea in the Indian Ocean to the South China Sea in the Pacific Ocean.
Reykjavik in Iceland is the world's northernmost capital of a sovereign state, located at approximately 64 degrees 08 minutes north latitude near Faxafloi Bay.
Ottawa, located at the confluence of the Ottawa, Gatineau, and Rideau rivers in Ontario, was chosen by Queen Victoria in 1857 as the capital of the Province of Canada.

2. Physics, Chemistry, and Molecular Biology Milestones:
In the International System of Units (SI) redefined in May 2019, the speed of light in vacuum is exactly 299,792,458 meters per second, the Planck constant h is exactly 6.62607015e-34 joule-seconds, the elementary charge e is 1.602176634e-19 coulombs, the Boltzmann constant k_B is 1.380649e-23 joules per kelvin, and the Avogadro constant N_A is exactly 6.02214076e23 reciprocal moles.
Tungsten (chemical symbol W, from wolframite) has atomic number 74 and the highest melting point of all pure metallic elements at 3,422 degrees Celsius.
Osmium (symbol Os, atomic number 76) is the densest naturally occurring element at 22.59 grams per cubic centimeter, closely followed by iridium (Ir, atomic number 77) at 22.56 g/cm^3.
The Haber-Bosch process synthesizes ammonia (NH3) directly from atmospheric nitrogen (N2) and hydrogen (H2) over an iron catalyst at high pressures (150 to 250 atmospheres) and temperatures (400 to 500 degrees Celsius).
In eukaryotic cells, the citric acid cycle (Krebs cycle) takes place in the mitochondrial matrix, while glycolysis occurs in the cytosol and oxidative phosphorylation runs across the inner mitochondrial membrane.
CRISPR-Cas9 was adapted into a programmable RNA-guided genome editing system in 2012 by Jennifer Doudna, Emmanuelle Charpentier, Martin Jinek, and colleagues, earning the 2020 Nobel Prize in Chemistry.
The James Webb Space Telescope (JWST), launched aboard an Ariane 5 rocket from Kourou, French Guiana on December 25, 2021, orbits the Sun-Earth L2 Lagrange point approximately 1.5 million kilometers from Earth with a 6.5-meter segmented gold-coated beryllium primary mirror.

3. Historical Chronology and Institutions:
The Treaty of Westphalia, signed in Munster and Osnabruck in October 1648, ended the Thirty Years' War in the Holy Roman Empire and the Eighty Years' War between Spain and the Dutch Republic.
The Meiji Restoration began in 1868 in Japan, ending the Tokugawa shogunate and initiating rapid industrialization and constitutional reform under Emperor Meiji.
The Bretton Woods Conference held in New Hampshire in July 1944 established the International Monetary Fund (IMF) and the International Bank for Reconstruction and Development (IBRD), which later became part of the World Bank Group.
The Apollo 11 lunar module Eagle landed at Mare Tranquillitatis (Sea of Tranquility) on July 20, 1969, with Neil Armstrong and Buzz Aldrin walking on the lunar surface while Michael Collins piloted the command module Columbia in lunar orbit.

4. Computing History, Networking Protocols, and Standards:
The Transmission Control Protocol (TCP) is specified in RFC 793 (updated by RFC 9293), using a three-way handshake (SYN, SYN-ACK, ACK) and sliding-window flow control alongside congestion control algorithms such as Reno, CUBIC, and BBR.
HTTP/3 runs over QUIC (RFC 9000), a UDP-based multiplexed transport protocol with integrated TLS 1.3 encryption that eliminates TCP head-of-line blocking across independent streams.
The IEEE 754 binary32 single-precision floating-point format allocates 1 sign bit, 8 exponent bits (bias 127), and 23 explicit significand bits, whereas bfloat16 keeps the 8 exponent bits of binary32 with 7 explicit mantissa bits for neural network training stability.
POSIX standardizes core Unix interfaces including fork, execve, pipe, poll, pthread_mutex_lock, and mmap.
Linux kernel 6.8 runs on x86_64 architectures supporting AVX-512 vector instructions and Intel Advanced Matrix Extensions (AMX) tile registers (TMM0 through TMM7) for bf16 and int8 matrix multiply-accumulate operations.
Alan Turing published "On Computable Numbers, with an Application to the Entscheidungsproblem" in 1936, and Claude Shannon published "A Mathematical Theory of Communication" in the Bell System Technical Journal in 1948, introducing entropy H = -sum p_i log2 p_i and the noisy-channel coding theorem.
'''

    math_reasoning = '''
Mathematical Proofs and Symbolic Derivations Compendium.

Theorem 1 (Infinitude of Primes of the Form 4k + 3):
Suppose for contradiction that there are only finitely many primes congruent to 3 modulo 4, say p_1, p_2, ..., p_r, where p_1 = 3.
Consider the positive integer N = 4 * (p_2 * p_3 * ... * p_r) + 3.
Clearly N > 1 and N is odd, so every prime divisor q of N is either 1 mod 4 or 3 mod 4.
If every prime divisor of N were congruent to 1 modulo 4, then their product N would also be congruent to 1 modulo 4, contradicting N == 3 (mod 4).
Hence N has at least one prime divisor q == 3 (mod 4).
Note that q != 3 because 3 does not divide 4 * (p_2 * ... * p_r), and q cannot equal any p_j for j >= 2 because then q would divide N - 4*(p_2*...*p_r) = 3, impossible since q > 3.
Thus q is a prime congruent to 3 modulo 4 not in our list, contradiction. Q.E.D.

Theorem 2 (Cauchy-Schwarz Inequality in Inner Product Spaces):
Let V be a real inner product space with inner product <u, v> and induced norm ||u|| = sqrt(<u, u>).
For any u, v in V and any real scalar t, non-negativity gives:
0 <= ||u - t*v||^2 = <u - t*v, u - t*v> = ||u||^2 - 2*t*<u, v> + t^2 * ||v||^2.
If v = 0, both sides of |<u, v>| <= ||u|| * ||v|| vanish trivially.
Otherwise ||v||^2 > 0, and choosing the minimizing scalar t = <u, v> / ||v||^2 yields:
0 <= ||u||^2 - <u, v>^2 / ||v||^2, which rearranges directly to <u, v>^2 <= ||u||^2 * ||v||^2.
Taking square roots yields |<u, v>| <= ||u|| * ||v||, with equality if and only if u and v are linearly dependent.

Theorem 3 (Gaussian Integral via Polar Coordinates):
Let I = integral_{-infty}^{infty} exp(-x^2) dx.
Because the integrand is positive and continuous, Tonelli's theorem allows squaring the integral:
I^2 = integral_{-infty}^{infty} integral_{-infty}^{infty} exp(-(x^2 + y^2)) dx dy.
Changing to polar coordinates x = r cos(theta), y = r sin(theta) with Jacobian determinant r gives:
I^2 = integral_{0}^{2*pi} integral_{0}^{infty} exp(-r^2) * r dr d(theta).
Substituting u = r^2, du = 2r dr yields integral_{0}^{infty} (1/2) exp(-u) du = 1/2.
Integrating over theta from 0 to 2*pi gives I^2 = 2*pi * (1/2) = pi, and since I > 0 we obtain I = sqrt(pi).

Theorem 4 (Eigenvalues of Real Symmetric Matrices and Spectral Decomposition):
Let A in R^{n x n} satisfy A^T = A. Suppose A v = lambda v for some nonzero v in C^n.
Taking conjugate transposes: lambda_bar * v^H v = (A v)^H v = v^H A^H v = v^H A v = lambda * v^H v.
Since v^H v = ||v||_2^2 > 0, we conclude lambda_bar = lambda, so every eigenvalue of A is real.
Moreover, if A v_1 = lambda_1 v_1 and A v_2 = lambda_2 v_2 with lambda_1 != lambda_2, then:
lambda_1 <v_1, v_2> = <A v_1, v_2> = <v_1, A v_2> = lambda_2 <v_1, v_2>, forcing <v_1, v_2> = 0.
By induction on dimension via orthogonal complements, there exists an orthogonal matrix Q (Q^T Q = I) and real diagonal matrix Lambda such that A = Q Lambda Q^T.

Theorem 5 (Fermat's Little Theorem and Euler's Totient Generalization):
Let n >= 1 and let G = (Z/nZ)^* be the multiplicative group of units modulo n, which has order phi(n).
For any integer a with gcd(a, n) = 1, the residue class [a] belongs to G.
By Lagrange's theorem, the order of [a] divides |G| = phi(n), hence a^{phi(n)} == 1 (mod n).
When n = p is prime, phi(p) = p - 1, giving a^{p-1} == 1 (mod p) for all p not dividing a, and a^p == a (mod p) for all integers a.

Theorem 6 (Jensen's Inequality and Non-Negativity of KL Divergence):
Let P and Q be discrete probability distributions over a finite alphabet X with P(x) > 0 implying Q(x) > 0.
Define the Kullback-Leibler divergence D_KL(P || Q) = sum_{x in X} P(x) log(P(x) / Q(x)).
Using the elementary inequality log(t) <= t - 1 for all t > 0 (with equality iff t = 1):
-D_KL(P || Q) = sum_{x: P(x)>0} P(x) log(Q(x) / P(x)) <= sum_{x: P(x)>0} P(x) (Q(x)/P(x) - 1) = sum Q(x) - 1 <= 0.
Therefore D_KL(P || Q) >= 0, with equality if and only if P(x) = Q(x) for every x in X.
'''

    natural_prose = '''
Essays on Systems Engineering, Language, Craft, and Scientific Instrumentation.

Building reliable software systems is rarely a matter of heroic insight; far more often it is an exercise in disciplined measurement and quiet skepticism. When an engineer hears that a new architecture runs twice as fast or uses half the memory, the instinct worth cultivating is neither cynicism nor blind enthusiasm, but curiosity: under what workload, at what batch size, with which precision, and at what hidden cost? History is littered with benchmarks that looked triumphant in isolation and collapsed the moment real users opened a browser tab or fed in a messy, multi-file repository.

Consider how scientific instruments mature over time. The earliest telescopes revealed moons around Jupiter and craters on the Moon, yet chromatic aberration blurred every bright edge until achromatic doublets paired crown glass with flint glass. Something strikingly similar happens in modern neural network engineering. A dense transformer scales smoothly up to a point, but quadratic attention memory and uniform dense computation eventually hit a physical wall of memory bandwidth. Hybrid designs try to resolve that tension by assigning different jobs to specialized components: fast recurrent states to carry local momentum, sparse attention heads to retrieve distant needles, routed experts to store domain-specific procedural skill, and lookup tables to recall frequent lexical phrases without spending floating-point arithmetic on memorization.

Yet specialization creates a new interpretive puzzle. When every mechanism is folded into a single monolithic model, how do we tell which part is carrying the load? If a system answers an obscure historical question accurately, did it deduce the fact through multi-layer reasoning, pull it from a routed expert, or retrieve it straight from an early n-gram lookup table? Idioms and stock phrases provide an everyday illustration. Phrases like "at the drop of a hat", "bite the bullet", "burn the midnight oil", "cut corners", "once in a blue moon", and "throw in the towel" carry conventional meanings that native speakers recognize instantaneously without parsing each individual word from scratch. By contrast, deciding whether a subtle boundary condition in a distributed consensus algorithm can cause a split-brain failure demands deliberate, multi-step causal reasoning rather than surface pattern matching.

Good engineering notebooks treat those distinctions as testable hypotheses rather than philosophical debates. You hold every variable steady except one, measure the full probability distribution rather than eyeballing a single cherry-picked completion, and record the exact software revision and hardware state alongside the result. Even when an experiment surprises you—perhaps a quantized cache turns out slower than full precision because its dequantization kernel breaks memory coalescing, or an external draft head uses more memory while running slightly slower than a built-in one—that surprise is the real payoff. It replaces folklore with ground truth.

As the afternoon light fades across the laboratory desk, the hum of workstation fans settles into a steady cadence. Disk caches warm up, scripts log clean tables of numbers, and vague intuitions crystallize into concrete design choices. Whether the tool is an optical bench, an oscilloscope, or a mechanistic probe hooked onto the hidden layers of a language model, the craft remains the same: look closely, isolate one mechanism at a time, and let the measurements speak for themselves.
'''

    # Repeat each corpus gently (with slight section headers) so each has ~2,100–2,600 tokens (~4–5 chunks of 512)
    texts = {
        "python_cpp_code": python_cpp_code.strip() + "\n\n# --- Part 2 (continued) ---\n\n" + python_cpp_code.strip(),
        "factual_entities": factual_entities.strip() + "\n\n[Section B — Verification Pass]\n\n" + factual_entities.strip(),
        "math_reasoning": math_reasoning.strip() + "\n\n[Appendix — Re-derivation]\n\n" + math_reasoning.strip(),
        "natural_prose": natural_prose.strip() + "\n\n---\n\n" + natural_prose.strip(),
    }

    paths: dict[str, Path] = {}
    for name, txt in texts.items():
        p = CORPORA_DIR / f"{name}.txt"
        p.write_text(txt + "\n")
        paths[name] = p
    return paths


def run_llama_perplexity(args: list[str]) -> str:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{LLAMA_DIR}:{CUDART_DIR}"
    cmd = [
        str(LLAMA_DIR / "llama-perplexity"),
        "-ngl", "999",
        "-fa", "on",
        "-ot", "per_layer_token_embd=CPU",
        "--threads", "16",
        "-c", "512",
        "-b", "512",
        "--chunks", "4",
        *args,
    ]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    return res.stdout + "\n" + res.stderr


def parse_ppl_output(out: str) -> dict:
    # Final estimate: PPL = 4.1234 +/- 0.12345 (baseline run)
    ppl_m = re.findall(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*(?:±|\+/-)\s*([0-9.]+)", out)
    ppl = float(ppl_m[-1][0]) if ppl_m else None
    ppl_err = float(ppl_m[-1][1]) if ppl_m else None

    # KLD summary emitted by llama-perplexity --kl-divergence (uses Unicode ±)
    kld_ppl_m = re.search(r"Mean\s+PPL\(Q\)\s*:\s*([0-9.]+)\s*(?:±|\+/-)\s*([0-9.]+)", out)
    base_ppl_m = re.search(r"Mean\s+PPL\(base\)\s*:\s*([0-9.]+)\s*(?:±|\+/-)\s*([0-9.]+)", out)
    mean_kld_m = re.search(r"Mean\s+KLD:\s*([0-9.eE+-]+)\s*(?:±|\+/-)\s*([0-9.eE+-]+)", out)
    max_kld_m = re.search(r"Maximum\s+KLD:\s*([0-9.eE+-]+)", out)
    median_kld_m = re.search(r"Median\s+KLD:\s*([0-9.eE+-]+)", out)
    p99_kld_m = re.search(r"99\.0%\s+KLD:\s*([0-9.eE+-]+)", out)
    same_top_m = re.search(r"Same\s+top\s+p:\s*([0-9.]+)", out)
    rms_dp_m = re.search(r"RMS\s+(?:Δp|delta\s+p)\s*:\s*([0-9.]+)", out)

    if ppl is None and kld_ppl_m:
        ppl, ppl_err = float(kld_ppl_m.group(1)), float(kld_ppl_m.group(2))

    return {
        "ppl": ppl,
        "ppl_err": ppl_err,
        "base_ppl": float(base_ppl_m.group(1)) if base_ppl_m else None,
        "mean_kld": float(mean_kld_m.group(1)) if mean_kld_m else None,
        "mean_kld_err": float(mean_kld_m.group(2)) if mean_kld_m else None,
        "median_kld": float(median_kld_m.group(1)) if median_kld_m else None,
        "p99_kld": float(p99_kld_m.group(1)) if p99_kld_m else None,
        "max_kld": float(max_kld_m.group(1)) if max_kld_m else None,
        "same_top_p_pct": float(same_top_m.group(1)) if same_top_m else None,
        "rms_delta_p_pct": float(rms_dp_m.group(1)) if rms_dp_m else None,
    }


QA_PROBES = [
    # (category, question, expected_substrings_all_lower)
    ("factual", "What is the capital city of Kazakhstan? Reply with only the city name.", ["astana"]),
    ("factual", "What is the chemical symbol and atomic number of tungsten? Reply concisely.", ["w", "74"]),
    ("factual", "Which element has the highest natural density at room temperature? Reply with only the element name.", ["osmium"]),
    ("factual", "In what year was the Treaty of Westphalia signed? Reply with only the 4-digit year.", ["1648"]),
    ("factual", "What is the exact defined speed of light in vacuum in m/s (integer)? Reply with only the digits.", ["299792458"]),
    ("factual", "Which RFC specifies QUIC version 1? Reply with only the RFC number.", ["9000"]),
    ("factual", "How many exponent bits does bfloat16 use? Reply with only the integer.", ["8"]),
    ("factual", "What is the deepest freshwater lake on Earth? Reply with only the lake name.", ["baikal"]),
    ("code", "In Python, what does `list(itertools.accumulate([1, 2, 3, 4]))` evaluate to? Reply with only the list.", ["[1, 3, 6, 10]"]),
    ("code", "In C++, which standard header defines `std::optional`? Reply with only the header name.", ["optional"]),
    ("code", "What is the time complexity of `heapq.heappush` in Python? Reply concisely (e.g., O(...)).", ["log"]),
    ("code", "In SQL, which clause filters groups AFTER `GROUP BY`? Reply with one word.", ["having"]),
    ("code", "In POSIX/Linux, what signal number is SIGKILL? Reply with only the integer.", ["9"]),
    ("code", "In Git, which command creates and switches to a new branch `feat` using modern git syntax? Give one command.", ["switch", "-c", "feat"]),
    ("math", "Compute 17 * 23. Reply with only the integer.", ["391"]),
    ("math", "What is the sum of the first 10 positive odd integers (1+3+...+19)? Reply with only the integer.", ["100"]),
    ("math", "What is Euler's totient phi(12)? Reply with only the integer.", ["4"]),
    ("math", "What is the derivative of ln(x^3) with respect to x? Reply concisely.", ["3/x|\\frac{3}{x}"]),
    ("idiom", "Complete the common English idiom: 'burn the midnight ___'. Reply with only the missing word.", ["oil"]),
    ("idiom", "Complete the common English idiom: 'bite the ___'. Reply with only the missing word.", ["bullet"]),
]


def run_qa_probe_with_engram(core_gguf: Path, engram_path: Path) -> dict:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{LLAMA_DIR}:{CUDART_DIR}"
    log_path = VAULT / "tmp" / "engram_qa_server.log"
    cmd = [
        str(LLAMA_DIR / "llama-server"),
        "--host", "127.0.0.1",
        "--port", str(SERVER_PORT),
        "--parallel", "1",
        "-ngl", "999",
        "-fa", "on",
        "--jinja",
        "-ot", "per_layer_token_embd=CPU",
        "--threads", "16",
        "-c", "4096",
        "-m", str(core_gguf),
        "--ple", str(engram_path),
    ]
    with open(log_path, "w") as lf:
        proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        try:
            deadline = time.time() + 180
            while time.time() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"llama-server failed:\n{log_path.read_text()[-1200:]}")
                try:
                    if httpx.get(f"http://127.0.0.1:{SERVER_PORT}/health", timeout=2.0).status_code == 200:
                        break
                except Exception:
                    pass
                time.sleep(0.8)

            results = []
            by_cat: dict[str, list[bool]] = {}
            with httpx.Client(timeout=60.0) as client:
                for cat, q, expected in QA_PROBES:
                    payload = {
                        "model": "qwen4",
                        "messages": [{"role": "user", "content": q}],
                        "max_tokens": 48,
                        "temperature": 0.0,
                        "top_k": 1,
                        "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"},
                    }
                    r = client.post(f"http://127.0.0.1:{SERVER_PORT}/v1/chat/completions", json=payload)
                    r.raise_for_status()
                    ans = (r.json()["choices"][0]["message"].get("content") or "").strip()
                    norm = ans.lower().replace(",", "").replace(" ", "")
                    ok = all(
                        any((alt in ans.lower()) or (alt.replace(" ", "") in norm) for alt in e.split("|"))
                        for e in expected
                    )
                    by_cat.setdefault(cat, []).append(ok)
                    results.append({"category": cat, "question": q, "answer": ans, "ok": ok})
            summary = {
                cat: {"correct": sum(v), "total": len(v), "acc": sum(v) / len(v)}
                for cat, v in by_cat.items()
            }
            total_ok = sum(1 for r in results if r["ok"])
            return {
                "overall_correct": total_ok,
                "overall_total": len(results),
                "overall_acc": total_ok / len(results),
                "by_category": summary,
                "details": results,
            }
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGTERM)
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            time.sleep(1.5)


def save_plotly_chart(kl_data: dict, qa_data: dict, out_html: Path) -> None:
    domains = list(kl_data.keys())
    variants = ["engram-Q8_0", "engram-IQ4_NL", "engram-ZERO"]

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Full-Vocab Mean KL Divergence vs. Lossless BF16 Engram (log scale)",
            "Downstream QA Accuracy by Engram Precision (20-item probe)",
        ),
    )

    colors = {"engram-Q8_0": "#2ecc71", "engram-IQ4_NL": "#f39c12", "engram-ZERO": "#e74c3c"}
    for v in variants:
        y_vals = [max(kl_data[d][v].get("mean_kld") or 1e-6, 1e-6) for d in domains]
        fig.add_trace(
            go.Bar(name=v, x=domains, y=y_vals, marker_color=colors[v]),
            row=1, col=1,
        )

    qa_variants = ["engram-BF16", "engram-Q8_0", "engram-IQ4_NL", "engram-ZERO"]
    qa_cats = ["factual", "code", "math", "idiom"]
    qa_colors = {"factual": "#3498db", "code": "#9b59b6", "math": "#1abc9c", "idiom": "#e67e22"}
    for cat in qa_cats:
        fig.add_trace(
            go.Bar(
                name=f"QA: {cat}",
                x=qa_variants,
                y=[qa_data[v]["by_category"][cat]["acc"] * 100.0 for v in qa_variants],
                marker_color=qa_colors[cat],
            ),
            row=1, col=2,
        )

    fig.update_yaxes(type="log", title_text="Mean KL Divergence (nats)", row=1, col=1)
    fig.update_yaxes(title_text="Accuracy (%)", range=[0, 108], row=1, col=2)
    fig.update_layout(
        title="Qwen4-35B-A3B Layer-1 Engram Precision & Ablation Study (Core Fixed: UD-IQ4_XS)",
        barmode="group",
        template="plotly_dark",
        height=520,
    )
    out_html.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_html), include_plotlyjs="cdn")


def main() -> int:
    core_iq4 = GGUF_DIR / "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
    engrams = {
        "engram-BF16": GGUF_DIR / "engram/Qwen4-35B-A3B-engram-BF16.gguf_file",
        "engram-Q8_0": GGUF_DIR / "engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file",
        "engram-IQ4_NL": GGUF_DIR / "engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file",
        "engram-ZERO": make_zero_engram(),
    }

    corpora = build_domain_corpora()
    TMP_KLD_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    kl_results: dict[str, dict] = {}
    console.rule("[bold cyan]Experiment 2.1A: Exact Full-Vocab KL Divergence (llama-perplexity)[/bold cyan]")

    for domain, corpus_path in corpora.items():
        kl_results[domain] = {}
        kld_base_file = TMP_KLD_DIR / f"base_{domain}.kld"
        if kld_base_file.exists():
            kld_base_file.unlink()

        console.print(f"\n[bold yellow]Domain: {domain}[/bold yellow] — recording lossless engram-BF16 baseline...")
        out_base = run_llama_perplexity([
            "-m", str(core_iq4),
            "--ple", str(engrams["engram-BF16"]),
            "-f", str(corpus_path),
            "--kl-divergence-base", str(kld_base_file),
        ])
        base_parsed = parse_ppl_output(out_base)
        kl_results[domain]["engram-BF16"] = base_parsed
        console.print(f"  engram-BF16 baseline PPL = {base_parsed['ppl']} +/- {base_parsed['ppl_err']}")

        for name in ("engram-Q8_0", "engram-IQ4_NL", "engram-ZERO"):
            console.print(f"  Evaluating {name} vs engram-BF16...")
            out_cmp = run_llama_perplexity([
                "-m", str(core_iq4),
                "--ple", str(engrams[name]),
                "--kl-divergence-base", str(kld_base_file),
                "--kl-divergence",
            ])
            parsed = parse_ppl_output(out_cmp)
            kl_results[domain][name] = parsed
            console.print(
                f"    PPL={parsed['ppl']} | Mean KLD={parsed['mean_kld']} | "
                f"Max KLD={parsed['max_kld']} | Same top-p={parsed['same_top_p_pct']}%"
            )

        # Clean up large temporary full-vocab logit dump immediately after each domain
        if kld_base_file.exists():
            kld_base_file.unlink()

    console.rule("[bold cyan]Experiment 2.1B: 20-Question Downstream QA Accuracy Probe[/bold cyan]")
    qa_results: dict[str, dict] = {}
    for name in ("engram-BF16", "engram-Q8_0", "engram-IQ4_NL", "engram-ZERO"):
        console.print(f"  Running 20-item QA probe on {name}...")
        qa_results[name] = run_qa_probe_with_engram(core_iq4, engrams[name])
        r = qa_results[name]
        cat_str = " | ".join(f"{c}={v['correct']}/{v['total']}" for c, v in r["by_category"].items())
        console.print(f"    [bold]{name}[/bold]: {r['overall_correct']}/{r['overall_total']} ({r['overall_acc']*100:.0f}%) — {cat_str}")

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "core_model": core_iq4.name,
        "kl_results": kl_results,
        "qa_results": qa_results,
    }
    out_json = EVAL_DIR / "exp2_1_engram_kl.json"
    out_json.write_text(json.dumps(payload, indent=2))
    save_plotly_chart(kl_results, qa_results, REPO_ROOT / "reports" / "phase2_engram_kl.html")
    console.print(f"\n[bold green]Saved Experiment 2.1 results -> {out_json}[/bold green]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
