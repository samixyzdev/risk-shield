"""Simple load test for /score endpoint using httpx + asyncio."""

import asyncio
import statistics
import time

import httpx

BASE_URL = "http://localhost:8000"
N_REQUESTS = 500
CONCURRENCY = 20

SAMPLE_PAYLOAD = {
    "features": {
        "amount": 150.0,
        "hour_of_day": 14,
        "day_of_week": 3,
        "user_txn_count_1h": 2,
        "user_txn_count_24h": 5,
        "user_txn_count_7d": 15,
        "device_txn_count_1h": 1,
        "device_txn_count_24h": 3,
        "device_txn_count_7d": 10,
        "user_distinct_devices_30d": 2,
        "user_avg_amount_30d": 80.0,
        "user_max_amount_30d": 300.0,
        "amount_vs_user_avg": 1.875,
        "zip_mismatch": 0,
        "new_device_for_user_30d": 0,
        "new_email_domain_for_user_90d": 0,
        "card_bin_fraud_rate_30d": 0.01,
        "email_domain_risk_30d": 0.005,
    }
}


async def send_request(client: httpx.AsyncClient, latencies: list[float]):
    start = time.perf_counter()
    resp = await client.post(f"{BASE_URL}/score", json=SAMPLE_PAYLOAD)
    elapsed_ms = (time.perf_counter() - start) * 1000
    latencies.append(elapsed_ms)
    return resp.status_code


async def run_load_test():
    latencies: list[float] = []
    errors = 0
    semaphore = asyncio.Semaphore(CONCURRENCY)

    async with httpx.AsyncClient(timeout=30.0) as client:
        # Warmup
        await client.post(f"{BASE_URL}/score", json=SAMPLE_PAYLOAD)

        async def bounded_request():
            nonlocal errors
            async with semaphore:
                status = await send_request(client, latencies)
                if status != 200:
                    errors += 1

        start = time.perf_counter()
        tasks = [bounded_request() for _ in range(N_REQUESTS)]
        await asyncio.gather(*tasks)
        total_time = time.perf_counter() - start

    latencies.sort()
    print(f"\n{'='*50}")
    print(f"Load Test Results: {N_REQUESTS} requests, concurrency={CONCURRENCY}")
    print(f"{'='*50}")
    print(f"Total time:    {total_time:.2f}s")
    print(f"Throughput:    {N_REQUESTS / total_time:.1f} req/s")
    print(f"Errors:        {errors}")
    print(f"Mean latency:  {statistics.mean(latencies):.1f}ms")
    print(f"Median:        {statistics.median(latencies):.1f}ms")
    print(f"P95:           {latencies[int(len(latencies) * 0.95)]:.1f}ms")
    print(f"P99:           {latencies[int(len(latencies) * 0.99)]:.1f}ms")
    print(f"Max:           {max(latencies):.1f}ms")
    print(f"{'='*50}")


if __name__ == "__main__":
    asyncio.run(run_load_test())
