import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

DATASET_PATH = Path("data/prompts.jsonl")

TIER_1_PROMPTS = [
    "Extract all email addresses from this text: {text}",
    "Reformat this address into a standard format: {text}",
    "What is the capital of France?",
    "List the top 3 items from this list: {text}",
    "Convert this date to YYYY-MM-DD format: {text}",
    "Extract all phone numbers from this paragraph: {text}",
    "What is 2+2?",
    "Is this text positive or negative? {text}",
    "Find all URLs in this document: {text}",
    "Sort these numbers in ascending order: {text}",
    "Remove all punctuation from this sentence: {text}",
    "Convert this text to uppercase: {text}",
    "Count the number of words in this paragraph: {text}",
    "Extract the first name from this full name: {text}",
    "What color is the sky?",
    "Translate this greeting to Spanish: Hello",
    "Write 'yes' if the text contains a date, 'no' otherwise: {text}",
    "Combine these two sentences: {text}",
    "Replace all instances of 'good' with 'excellent' in: {text}",
    "Generate a comma-separated list from these items: {text}",
]

TIER_2_PROMPTS = [
    "Summarize this article in 3 sentences: {text}",
    "Classify this customer review as positive, negative, or neutral: {text}",
    "Analyze the sentiment of this social media post: {text}",
    "Extract the key arguments from this debate transcript: {text}",
    "Categorize this product into one of: Electronics, Clothing, Food, or Books: {text}",
    "Write a brief description of this dataset: {text}",
    "Identify the main topics in this document and assign each a relevance score: {text}",
    "Compare and contrast the two approaches described here: {text}",
    "Explain this technical concept in simple terms: {text}",
    "Organize this information into a structured outline: {text}",
    "Create a bullet-point summary of the key findings: {text}",
    "Tag each sentence with its function (claim, evidence, conclusion): {text}",
    "Map these requirements to the appropriate system components: {text}",
    "Extract all named entities (people, places, organizations): {text}",
    "Determine the priority level (high/medium/low) for each task: {text}",
    "Rewrite this paragraph to be more concise: {text}",
    "Identify potential biases in this argument: {text}",
    "Convert this unstructured data into a structured format: {text}",
    "Generate a FAQ from this documentation: {text}",
    "Create a study guide from these lecture notes: {text}",
]

TIER_3_PROMPTS = [
    "Design a complete microservices architecture for an e-commerce platform. Consider scalability, fault tolerance, data consistency, and deployment strategy. Provide specific technology recommendations and explain trade-offs.",
    "Analyze the ethical implications of using AI in hiring decisions. Consider bias, fairness, transparency, accountability, and regulatory compliance. Propose a framework for responsible implementation.",
    "Debug this distributed system: {text}. Identify the root cause, explain why it happens, and provide a complete fix with rollback strategy.",
    "Develop a business strategy for entering the autonomous vehicle market as a new startup. Analyze competitors, regulatory barriers, technology stack, funding requirements, and go-to-market timeline.",
    "Write a comprehensive test plan for a payment processing system handling $1M/day. Cover unit, integration, security, load, and disaster recovery testing with specific pass/fail criteria.",
    "Compare three machine learning approaches for fraud detection: supervised, unsupervised, and reinforcement learning. Analyze accuracy, interpretability, operational cost, and scalability for a real-time system processing 10K transactions/second.",
    "Design a data pipeline that processes 100TB/day with exactly-once semantics. Consider storage, compute, cost optimization, monitoring, and failure recovery. Provide architecture diagram description.",
    "Analyze the performance characteristics of this algorithm and propose optimizations: {text}. Include time/space complexity analysis, benchmarking methodology, and expected improvements.",
    "Create a migration plan for moving a monolith to microservices. Include dependency analysis, strangler fig pattern, data migration strategy, rollback plan, and timeline estimation.",
    "Draft a security incident response plan for a SaaS company. Cover detection, containment, eradication, recovery, and post-mortem phases with specific playbooks for different incident types.",
    "Evaluate the trade-offs between event sourcing, CQRS, and traditional CRUD for an order management system. Consider consistency requirements, query patterns, team expertise, and operational complexity.",
    "Write a detailed product specification for an AI code assistant. Include user personas, feature prioritization, success metrics, privacy considerations, pricing model, and competitive analysis.",
    "Design a multi-region database replication strategy with <100ms write latency and zero data loss. Compare synchronous vs asynchronous approaches, conflict resolution, and failover automation.",
    "Analyze the total cost of ownership for migrating 100 services from EC2 to Kubernetes. Include compute, networking, storage, operations, training, and migration costs with break-even analysis.",
    "Develop a comprehensive monitoring and observability strategy for a platform with 500+ microservices. Cover metrics, logs, traces, alerts, SLOs, SLIs, error budgets, and on-call procedures.",
]

import random  # noqa: E402


def generate_synthetic_prompts(count: int = 50) -> list[tuple[str, int]]:
    lorem_texts = [
        "The quick brown fox jumps over the lazy dog near the bank of the river.",
        "Product X delivers 40% faster performance than the previous generation while consuming 25% less power.",
        "The system consists of three main components: a web server, a database, and a caching layer that handles approximately 10,000 requests per second.",
        "Based on the analysis of Q4 earnings, revenue grew 15% year-over-year to $2.3 billion, driven primarily by cloud services and enterprise software sales.",
        "The algorithm first normalizes the input data, then applies a Fourier transform to extract frequency features, and finally classifies the result using a support vector machine with an RBF kernel.",
        "Customer reported that the login page returns a 502 error after entering valid credentials. The issue started after the latest deployment and affects approximately 5% of users on mobile Safari.",
        "In distributed systems, the CAP theorem states that you cannot simultaneously guarantee consistency, availability, and partition tolerance. This means you must make trade-offs based on your specific use case.",
        "The API accepts JSON payloads with fields: user_id (string, required), action (enum: create|update|delete, required), and timestamp (ISO 8601, optional, defaults to server time).",
    ]
    prompts: list[tuple[str, int]] = []
    tier1 = [random.choice(TIER_1_PROMPTS) for _ in range(count // 3)]
    tier2 = [random.choice(TIER_2_PROMPTS) for _ in range(count // 3)]
    tier3 = [random.choice(TIER_3_PROMPTS) for _ in range(count - len(tier1) - len(tier2))]
    for p in tier1:
        text = random.choice(lorem_texts)
        prompts.append((p.format(text=text), 1))
    for p in tier2:
        text = random.choice(lorem_texts)
        prompts.append((p.format(text=text), 2))
    for p in tier3:
        text = random.choice(lorem_texts)
        prompts.append((p.format(text=text), 3))
    random.shuffle(prompts)
    return prompts


def load_or_build_dataset(path: Path = DATASET_PATH) -> tuple[list[str], list[int]]:
    if path.exists():
        prompts, labels = [], []
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    record = json.loads(line)
                    prompts.append(record["prompt"])
                    labels.append(record["tier"])
        if prompts:
            logger.info("Loaded %d labeled prompts from %s", len(prompts), path)
            return prompts, labels

    logger.info("No dataset found at %s, generating synthetic data", path)
    raw = generate_synthetic_prompts(200)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for p, label in raw:
            f.write(json.dumps({"prompt": p, "tier": label}) + "\n")
    logger.info("Generated %d synthetic prompts → %s", len(raw), path)
    return [p for p, _ in raw], [label for _, label in raw]
