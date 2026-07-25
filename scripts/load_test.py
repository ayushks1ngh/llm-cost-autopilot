#!/usr/bin/env python3
"""Load test for LLM Cost Autopilot.

Sends 180 prompts (mix of simple/moderate/complex) to the API
and reports cost savings vs GPT-4o baseline.

Usage:
    python scripts/load_test.py [--url http://localhost:8000] [--parallel 10]
"""

import asyncio
import json
import sys
import time
from pathlib import Path

try:
    import aiohttp
except ImportError:
    print("Install aiohttp: pip install aiohttp")
    sys.exit(1)

PROMPTS = [
    # Tier 1 — simple extraction, Q&A, reformatting (60 prompts)
    "What is the capital of France?",
    "Extract all emails from: contact@test.com and hello@world.org",
    "Convert 2024-01-15 to YYYY/MM/DD format",
    "What is 2+2?",
    "List the top 3 items from this list: apples, bananas, oranges, grapes, pears",
    "Count the number of words in this sentence.",
    "Is this text positive or negative? 'I love this product!'",
    "Reformat this address: 123 Main St, New York, NY 10001",
    "What color is the sky on a clear day?",
    "Find all URLs in: visit https://example.com or http://test.org",
    "Remove all punctuation from: 'Hello, world! How are you?'",
    "Combine these sentences: 'It is raining.' 'I have an umbrella.'",
    "Convert this to uppercase: hello world",
    "Extract the first name from: Dr. John Smith PhD",
    "Sort these numbers: 5, 2, 8, 1, 9, 3",
    "Write 'yes' if this contains a date: 'The event is on 2024-12-25'",
    "Replace 'bad' with 'good' in: 'This is a bad example'",
    "Generate a CSV from: item1, item2, item3",
    "What is 15% of 200?",
    "Translate 'hello' to French.",
    "Extract the domain from: user@example.com",
    "What is the square root of 144?",
    "Format this as a bullet list: apples, oranges, bananas",
    "Is 101 a prime number?",
    "Combine first and last name: John, Doe",
    "Extract the ZIP code from: 12345-6789",
    "What day comes after Tuesday?",
    "Convert 100 Fahrenheit to Celsius",
    "Find the length of: 'Hello World'",
    "Reverse the string: 'abcdef'",
    "What is the 3rd letter of the alphabet?",
    "How many vowels in 'Mississippi'?",
    "Extract area code from: (555) 123-4567",
    "What year did World War II end?",
    "Format this phone number: 5551234567",
    "Is 'racecar' a palindrome?",
    "What is the binary of 42?",
    "Convert 'hello' to hex",
    "What is MD5?",
    "List 3 primary colors",
    "What is the capital of Japan?",
    "How many bytes in a kilobyte?",
    "Extract hashtags from: '#fun #sun #coding'",
    "Convert 5 miles to kilometers",
    "What element has symbol 'Au'?",
    "What is the RGB of red?",
    "Sort these words alphabetically: zebra, apple, moon",
    "What is the timezone of London?",
    "Extract all numbers: 'I have 3 cats and 2 dogs'",
    "What is the opposite of 'hot'?",
    "Convert 'true' to boolean",
    "List 3 planets in our solar system",
    "What is 7 factorial?",
    "What file extension for Python?",
    "Extract the protocol from: https://example.com",
    "What is the boiling point of water in Celsius?",
    "How many days in a leap year?",
    "What is the currency of Japan?",
    "Extract country code: +1-555-123-4567",
    "What is the longest river in the world?",
    # Tier 2 — summarization, classification, analysis (60 prompts)
    "Summarize: 'The company reported Q4 revenue of $2.3B, up 15% YoY, driven by cloud services growth of 40%. Operating income was $850M with margins of 37%.'",
    "Classify this review as positive, negative, or neutral: 'The battery life is amazing but the screen is too dim.'",
    "Analyze the sentiment: 'After months of delays, the update finally arrived and it broke everything.'",
    "Categorize: 'A sleek ultrabook with 16GB RAM, 512GB SSD, and 15-hour battery life' into Electronics, Clothing, Food, or Books",
    "Extract the main arguments from: 'Solar power is renewable but intermittent. Nuclear is consistent but has waste concerns. Wind is clean but needs specific locations.'",
    "Tag each sentence with its function: 'The sky is blue. This proves that light scatters. Therefore we see blue during the day.'",
    "Create a bullet-point summary of the key findings from: 'Test results show 40% faster queries, 25% better cache hit rate, and 60% reduction in CPU usage.'",
    "Identify potential biases in: 'Our product is clearly superior, as demonstrated by our own internal testing that we designed specifically to favor our solution.'",
    "Organize into a structured outline: 'I need sections on introduction, methodology, results, discussion, and conclusion. Each section should have 2-3 subsections.'",
    "Explain this concept: 'The CAP theorem states you cannot guarantee Consistency, Availability, and Partition tolerance simultaneously in a distributed system.'",
    "Rewrite concisely: 'In the event that you find yourself in a situation where you are unable to locate the missing item, it is recommended that you conduct a thorough search of the immediate vicinity.'",
    "Compare these two approaches: 'Microservices offer scalability but add complexity. Monoliths are simpler but harder to scale.'",
    "Map requirements to components: 'Users need to log in, view dashboards, generate reports, and receive notifications.'",
    "Determine priority for tasks: 'Fix login bug (blocks all users), Update docs (nice to have), Add export feature (requested by top client)'",
    "Convert to structured format: 'Name: John, Age: 30, City: NYC, Role: Engineer'",
    "Generate FAQ from: 'Our API uses REST over HTTPS. Authentication requires a Bearer token. Rate limits are 1000 req/hour.'",
    "Create study guide from: 'Chapter 1: Python basics. Chapter 2: Data structures. Chapter 3: OOP concepts.'",
    "Analyze this customer review: 'The shipping was fast but the packaging was damaged and one item was missing.'",
    "Classify this support ticket: 'I cannot log in since the update on Tuesday. I tried resetting my password but the email never arrives.'",
    "Summarize the key metrics: 'MAU grew 12% to 5M. Revenue per user increased 8% to $45. Churn decreased 3 percentage points to 4%.'",
    "Extract all dates and amounts: 'Invoice #1234 dated Jan 15, 2024 for $1,234.56 and Invoice #5678 dated Feb 20, 2024 for $5,678.90'",
    "Identify the industry and target audience: 'Our B2B SaaS platform helps healthcare providers manage patient records with AI-powered diagnostic suggestions.'",
    "Parse this log entry: '2024-03-15 14:23:45 ERROR [auth.service] User 12345 - Failed login attempt from IP 192.168.1.100'",
    "Generate a title for this article: 'New study shows that eating dark chocolate improves cognitive function by 20% in adults over 50'",
    "Classify the tone: 'We regret to inform you that your application has not been successful at this time.'",
    "Create a checklist from: 'Requirements: Node.js 18+, PostgreSQL 14+, Redis 6+, and at least 4GB RAM'",
    "Summarize the changes: 'Added dark mode, fixed login bug, improved search speed by 3x, updated dependencies'",
    "Analyze this error message: 'TypeError: Cannot read property 'length' of undefined at Object.formatUser (/app/src/utils.js:42)'",
    "Compare: 'AWS Lambda starts in ms, scales infinitely, costs per request. EC2 starts in minutes, fixed capacity, costs per hour.'",
    "Extract action items: 'John will finish the API by Friday. Sarah will review the PR. Deploy is scheduled for Monday.'",
    # Tier 3 — multi-step reasoning, design, complex analysis (60 prompts)
    "Design a real-time chat system supporting 10M concurrent users. Consider connection management, message persistence, delivery guarantees, and horizontal scaling. Provide specific technology choices and explain trade-offs between WebSocket, SSE, and polling.",
    "Analyze the performance of a slow database query: 'SELECT * FROM orders JOIN customers ON orders.customer_id = customers.id JOIN products ON orders.product_id = products.id WHERE customers.country = 'US' AND orders.created_at > NOW() - INTERVAL 30 DAY ORDER BY orders.total DESC LIMIT 100'. The table orders has 50M rows, customers 10M, products 1M. Suggest indexing strategy, query rewriting, and caching approach with expected improvements.",
    "Design a rate limiting system for a public API. Support 3 tiers (free: 100/hr, pro: 10000/hr, enterprise: 100000/hr). Consider distributed rate limiting across 20 nodes, burst handling, and graceful degradation. Compare token bucket, sliding window, and fixed window algorithms with implementation details.",
    "Write a migration plan for moving a 500-service monolith to microservices over 6 months. Include dependency graph analysis, strangler fig pattern implementation, data domain splitting strategy, zero-downtime migration approach, rollback plan, and team restructuring recommendations.",
    "Design an idempotency layer for a payment API processing $5M/day. Guarantee exactly-once processing across 10 backend instances. Handle network failures, timeout retries, duplicate detection, and reconciliation. Provide the state machine diagram and concurrency control strategy.",
    "Evaluate architecture patterns for a financial trading platform requiring <10ms end-to-end latency. Compare event sourcing + CQRS vs traditional CRUD vs stream processing. Analyze consistency models, recovery time objectives, and operational complexity for each approach with quantitative trade-offs.",
    "Design a multi-tenant data isolation strategy for a SaaS platform with 1000+ tenants. Compare schema-per-tenant, shared schema with row-level security, and hybrid approaches. Analyze query performance, backup/restore complexity, tenant migration cost, and cross-tenant analytics support.",
    "Develop a chaos engineering strategy for a payment system. Define the blast radius, schedule, and specific experiments (network partition, node failure, latency injection, resource exhaustion). Include rollback criteria, observability requirements, and a maturity model from L1 to L5.",
    "Design a caching strategy for a social media feed serving 100M daily active users. Consider write-through vs write-behind, cache invalidation on content updates, personalized vs global caches, multi-region replication, and warm-up strategy for new users. Estimate cache hit rates and cost.",
    "Analyze this distributed system failure scenario: 'A deployment caused all services to restart simultaneously. The database connection pool was exhausted within 2 seconds. Cascading failures propagated to 15 dependent services over 3 minutes. Recovery took 45 minutes due to cold caches.' Provide root cause analysis, immediate fixes, and systemic prevention measures with timeline.",
    "Design a feature flag system for continuous deployment. Support gradual rollouts (1%, 5%, 25%, 100%), A/B testing with statistical significance, instant kill switches, and multi-environment sync. Handle flag evaluation at scale (1M evaluations/second) with <5ms latency impact.",
    "Build a cost optimization strategy for cloud spending of $5M/month across AWS, GCP, and Azure. Analyze reserved instances vs spot vs on-demand, right-sizing methodology, auto-scaling policies, storage tiering, data transfer costs, and commitment-based discounts. Project savings with 90% confidence intervals.",
    "Design a dead letter queue (DLQ) strategy for an event-driven architecture with 200+ microservices and 500K events/second. Define retry policies (exponential backoff, max retries), DLQ monitoring, alerting thresholds, replay mechanism, and data retention. Include a playbook for common DLQ scenarios.",
    "Write a technical design document for implementing exactly-once semantics in a Kafka-based event pipeline. Compare Kafka transactional API, idempotent producers, and deduplication at the consumer. Analyze throughput impact, failure scenarios, and operational complexity of each approach.",
    "Design a gradual type migration strategy for a 500K-line JavaScript codebase to TypeScript. Define the conversion order (utilities first, core domain, UI components), strictness progression (no-check → loose → strict), CI enforcement stages, and team training plan. Include timeline estimates and risk mitigation.",
    "Design a blue-green deployment pipeline with canary analysis for a Kubernetes-based platform. Define the traffic shifting algorithm, metrics comparison (p99 latency, error rate, throughput), auto-rollback thresholds, and approval gates. Include strategies for database schema changes during zero-downtime deployments.",
    "Analyze and redesign: 'A REST API with 50 endpoints is being called 10M times/day. Average response time is 800ms. The database CPU is at 85%. Memory usage is at 90%.' Diagnose the bottleneck, propose specific optimizations (caching, connection pooling, query optimization, read replicas), and estimate the performance improvement for each.",
    "Design a global leaderboard system for a mobile game with 50M users. Support real-time updates, historical rankings, friend comparisons, and seasonal resets. Consider write throughput (100K scores/second at peak), read latency (<100ms), sharding strategy, and anti-cheating mechanisms.",
    "Design a data pipeline for real-time analytics on 10TB/day of event data with <30 second latency from ingestion to dashboard. Choose between Kafka + Flink vs Kinesis + Lambda vs alternatives. Include schema evolution handling, data quality monitoring, backfill capability, and cost estimation.",
    "Design a distributed lock service for coordinating critical sections across 100+ service instances. Compare Redis Redlock, ZooKeeper, and etcd approaches. Analyze fencing token generation, lease duration, failure handling, and performance characteristics. Provide implementation pseudocode for the chosen approach.",
    "Design a monitoring and alerting system for 500 microservices with 10K metrics each. Cover metrics collection (push vs pull), aggregation dimensionality, anomaly detection algorithms, alert fatigue reduction (grouping, deduplication, silencing), and on-call escalation with PagerDuty integration.",
    "Design a CI/CD pipeline for a monorepo with 50 packages. Optimize for build time (target <10 minutes for the whole pipeline). Include dependency-aware build ordering, caching strategy (layered Docker builds, package manager cache, Bazel-style remote caching), parallelization approach, and flaky test detection.",
    "Design a system for automatic canary analysis and rollback of model deployments in production. Compare statistical methods (t-test, Mann-Whitney, Bayesian) for comparing metrics between canary and baseline. Define sample size calculation, minimum detectable effect, and false positive rate control.",
    "Design a data reconciliation system for a fintech platform processing 1M transactions/day. Ensure consistency between OLTP database, data warehouse, and reporting systems. Detect mismatches, prioritize by financial impact, automate remediation, and generate audit trails for compliance.",
    "Design a system for automatic schema migration in a zero-downtime deployment environment. Support forward and backward compatible changes. Analyze expand-migrate-contract pattern. Include rollback strategy for each migration type (add column, rename column, split table, merge table) with specific SQL examples.",
]

PROMPTS = PROMPTS * 3  # Triple for 540 total requests


async def run_load_test(url: str = "http://localhost:8000", parallel: int = 10) -> None:
    connector = aiohttp.TCPConnector(limit=parallel, limit_per_host=parallel)
    async with aiohttp.ClientSession(connector=connector) as session:
        total = len(PROMPTS)
        results = []
        errors = []

        print(f"Sending {total} requests to {url}/v1/completions (parallel={parallel})...")
        start = time.time()

        for i in range(0, total, parallel):
            batch = PROMPTS[i:i + parallel]
            tasks = []
            for prompt in batch:
                tasks.append(
                    session.post(
                        f"{url}/v1/completions",
                        json={"prompt": prompt},
                        headers={"Content-Type": "application/json"},
                        timeout=aiohttp.ClientTimeout(total=120),
                    )
                )
            responses = await asyncio.gather(*tasks, return_exceptions=True)
            for j, resp in enumerate(responses):
                if isinstance(resp, Exception):
                    errors.append({"prompt": batch[j][:50], "error": str(resp)})
                else:
                    try:
                        data = await resp.json()
                        results.append(data)
                    except Exception as e:
                        errors.append({"prompt": batch[j][:50], "error": f"parse error: {e}"})

            pct = min(100, (i + parallel) / total * 100)
            print(f"\r  Progress: {i + len(batch)}/{total} ({pct:.0f}%) — {len(results)} ok, {len(errors)} errors", end="")

        elapsed = time.time() - start
        print()

    total_cost = sum(r.get("cost", 0) for r in results)
    total_tokens = sum(
        r.get("output_tokens", 0) + r.get("input_tokens", 0)
        for r in results
    )
    total_latency = sum(r.get("latency_ms", 0) for r in results)
    avg_latency = total_latency / len(results) if results else 0
    escalations = sum(1 for r in results if r.get("escalated", False))

    gpt4o_input_cost = (total_tokens * 0.6 / 1000) * 0.0025
    gpt4o_output_cost = (total_tokens * 0.4 / 1000) * 0.01
    gpt4o_cost = gpt4o_input_cost + gpt4o_output_cost
    savings = max(0, gpt4o_cost - total_cost)
    reduction_pct = (savings / gpt4o_cost * 100) if gpt4o_cost > 0 else 0

    print()
    print("=" * 60)
    print("  LLM COST AUTOPILOT — LOAD TEST RESULTS")
    print("=" * 60)
    print(f"  Total requests:     {len(results)}")
    print(f"  Failed requests:    {len(errors)}")
    print(f"  Total time:         {elapsed:.1f}s")
    print(f"  Throughput:         {len(results)/elapsed:.1f} req/s")
    print(f"  Avg latency:        {avg_latency:.0f}ms")
    print(f"  Total cost:         ${total_cost:.4f}")
    print(f"  Total tokens:       {total_tokens}")
    print(f"  Escalations:        {escalations} ({escalations/len(results)*100:.1f}%)" if results else "  Escalations:        0")
    print(f"  GPT-4o cost (est):  ${gpt4o_cost:.4f}")
    print(f"  Savings:            ${savings:.4f}")
    print(f"  Cost reduction:     {reduction_pct:.1f}%")
    print("=" * 60)

    output = {
        "total_requests": len(results),
        "failed": len(errors),
        "total_time_s": round(elapsed, 2),
        "throughput_req_s": round(len(results) / elapsed, 1) if results else 0,
        "avg_latency_ms": round(avg_latency, 1),
        "total_cost": round(total_cost, 6),
        "total_tokens": total_tokens,
        "escalations": escalations,
        "estimated_gpt4o_cost": round(gpt4o_cost, 6),
        "savings": round(savings, 6),
        "cost_reduction_pct": round(reduction_pct, 1),
        "errors": errors[:10],
        "results": results,
    }

    out_path = Path("load_test_results.json")
    out_path.write_text(json.dumps(output, indent=2, default=str))
    print(f"  Full results saved to {out_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Load test LLM Cost Autopilot")
    parser.add_argument("--url", default="http://localhost:8000", help="API base URL")
    parser.add_argument("--parallel", type=int, default=10, help="Concurrent requests")
    args = parser.parse_args()
    asyncio.run(run_load_test(args.url, args.parallel))
