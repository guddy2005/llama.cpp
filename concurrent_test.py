import urllib.request
import urllib.error
import json
import time
import uuid
import argparse
import statistics
from concurrent.futures import ThreadPoolExecutor, as_completed

parser = argparse.ArgumentParser()
parser.add_argument("--url", default="http://127.0.0.1:8001/api/chat")
parser.add_argument("--requests", type=int, default=10)
parser.add_argument("--concurrency", type=int, default=10)
parser.add_argument("--timeout", type=int, default=120)
parser.add_argument("--same-session", action="store_true")
args = parser.parse_args()

questions = [
    "Hi, I am looking for a 2 BHK apartment in Parkville. Could you share the details?",
    "What is the starting price of apartments in the Parkville project?",
    "Where exactly is the Parkville project located?",
    "What amenities and facilities are available for residents?",
    "Do you have any 3 BHK apartments available?",
    "What are the available payment plans for purchasing a flat?",
    "Is dedicated car parking included with the apartments?",
    "When is the expected possession date of the project?",
    "Can I arrange a site visit to see the property?",
    "Are there any current offers or discounts for buyers?"
]


run_id = str(uuid.uuid4())[:8]
results = []

def send_request(index):
    session_id = (
        f"concurrent-test-{run_id}"
        if args.same_session
        else f"concurrent-test-{run_id}-{index}"
    )

    question = questions[(index - 1) % len(questions)]

    payload = {
        "question": question,
        "session_id": session_id
    }

    data = json.dumps(payload).encode("utf-8")

    request = urllib.request.Request(
        args.url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    start = time.perf_counter()

    try:
        with urllib.request.urlopen(request, timeout=args.timeout) as response:
            body = response.read().decode("utf-8")
            elapsed = time.perf_counter() - start

            try:
                response_data = json.loads(body)
                answer = response_data.get("answer", "")
                engine = response_data.get("engine", "unknown")
            except json.JSONDecodeError:
                answer = body[:200]
                engine = "unknown"

            return {
                "id": index,
                "question": question,
                "answer": answer,
                "engine": engine,
                "status": response.status,
                "time": elapsed,
                "success": 200 <= response.status < 300,
                "error": None
            }

    except urllib.error.HTTPError as e:
        elapsed = time.perf_counter() - start
        return {
            "id": index,
            "question": question,
            "answer": "",
            "engine": "unknown",
            "status": e.code,
            "time": elapsed,
            "success": False,
            "error": e.read().decode("utf-8", errors="replace")[:200]
        }

    except Exception as e:
        elapsed = time.perf_counter() - start
        return {
            "id": index,
            "question": question,
            "answer": "",
            "engine": "unknown",
            "status": None,
            "time": elapsed,
            "success": False,
            "error": str(e)
        }


print("\n========== PARKVILLE CONCURRENT TEST ==========")
print(f"URL         : {args.url}")
print(f"Requests    : {args.requests}")
print(f"Concurrency : {args.concurrency}")
print("Starting test...\n")

overall_start = time.perf_counter()

with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
    futures = [
        executor.submit(send_request, i + 1)
        for i in range(args.requests)
    ]

    for future in as_completed(futures):
        result = future.result()
        results.append(result)

        status = result["status"] or "ERROR"

        print(f"\nRequest {result['id']:03d} | Status: {status}")
        print(f"Question : {result['question']}")
        print(f"Answer   : {result['answer']}")
        print(f"Engine   : {result['engine']}")
        print(f"Time     : {result['time']:.2f}s")

total_time = time.perf_counter() - overall_start

successful = [r for r in results if r["success"]]
failed = [r for r in results if not r["success"]]
times = [r["time"] for r in results]

print("\n============== TEST SUMMARY ==============")
print(f"Total Requests     : {len(results)}")
print(f"Successful         : {len(successful)}")
print(f"Failed             : {len(failed)}")
print(f"Success Rate       : {len(successful)/len(results)*100:.2f}%")
print(f"Total Time         : {total_time:.2f}s")
print(f"Average Latency    : {statistics.mean(times):.2f}s")
print(f"Median Latency     : {statistics.median(times):.2f}s")
print(f"Maximum Latency    : {max(times):.2f}s")
print(f"Minimum Latency    : {min(times):.2f}s")
print(f"Throughput         : {len(results)/total_time:.2f} requests/sec")

if failed:
    print("\nFailed request details:")
    for r in failed:
        print(f"Request {r['id']}: {r['error']}")

print("\n==========================================")
