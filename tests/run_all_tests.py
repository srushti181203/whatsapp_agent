"""
RAG Test Suite - Master Runner
Runs all RAG tests in sequence with summary reporting
"""

import subprocess
import sys
import time
from pathlib import Path

# Get the tests directory
TESTS_DIR = Path(__file__).parent
PROJECT_ROOT = TESTS_DIR.parent

def run_test(script_name, description):
    """Run a single test script and return results."""
    script_path = TESTS_DIR / script_name
    
    print(f"\n{'='*80}")
    print(f"▶️  RUNNING: {description}")
    print(f"{'='*80}")
    print(f"File: {script_path}\n")
    
    start_time = time.time()
    
    try:
        # Run the test
        result = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=str(PROJECT_ROOT),
            capture_output=False,
            timeout=120
        )
        
        elapsed = time.time() - start_time
        
        if result.returncode == 0:
            print(f"\n✅ PASSED in {elapsed:.2f}s")
            return True, elapsed
        else:
            print(f"\n❌ FAILED with exit code {result.returncode}")
            return False, elapsed
            
    except subprocess.TimeoutExpired:
        print(f"\n⏱️  TIMEOUT after 120 seconds")
        return False, 120.0
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        return False, 0.0


def main():
    """Run all tests and generate summary."""
    
    print("\n" + "="*80)
    print("🧪 RAG TEST SUITE - MASTER RUNNER")
    print("="*80)
    print(f"Started at: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Project Root: {PROJECT_ROOT}")
    print(f"Tests Directory: {TESTS_DIR}\n")
    
    # Define tests to run
    tests = [
        ("test_rag_ingest_retrieval.py", "Unit Tests - Ingest & Retrieval"),
        ("demo_rag_workflow.py", "Practical Demonstrations"),
        ("test_rag_integration.py", "Integration Tests"),
    ]
    
    # Track results
    results = []
    total_time = 0
    
    # Run each test
    for script, description in tests:
        passed, elapsed = run_test(script, description)
        results.append({
            'script': script,
            'description': description,
            'passed': passed,
            'time': elapsed
        })
        total_time += elapsed
    
    # Print summary
    print(f"\n\n{'='*80}")
    print("📊 TEST SUMMARY")
    print("="*80 + "\n")
    
    passed_count = sum(1 for r in results if r['passed'])
    total_count = len(results)
    
    for result in results:
        status = "✅ PASSED" if result['passed'] else "❌ FAILED"
        print(f"{status:12} | {result['description']:35} | {result['time']:6.2f}s")
    
    print(f"\n{'='*80}")
    print(f"Results: {passed_count}/{total_count} tests passed")
    print(f"Total Time: {total_time:.2f}s")
    print(f"Completed at: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)
    
    # Final status
    if passed_count == total_count:
        print("\n🎉 ALL TESTS PASSED!")
        return 0
    else:
        failed = total_count - passed_count
        print(f"\n⚠️  {failed} test(s) failed")
        return 1


if __name__ == "__main__":
    try:
        exit_code = main()
        sys.exit(exit_code)
    except KeyboardInterrupt:
        print("\n\n⚠️  Test execution interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Fatal error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
