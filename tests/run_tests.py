#!/usr/bin/env python3
"""
Test runner script for CryptoML trading system.

This script provides convenient ways to run different test suites:
- Unit tests only
- Integration tests only 
- Performance tests
- Full test suite with coverage
"""

import sys
import argparse
import subprocess
from pathlib import Path


def run_command(cmd, description):
    """Run command and handle output."""
    print(f"\n{'='*60}")
    print(f"Running: {description}")
    print(f"Command: {' '.join(cmd)}")
    print(f"{'='*60}")
    
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print(result.stdout)
        if result.stderr:
            print("STDERR:", result.stderr)
        return True
    except subprocess.CalledProcessError as e:
        print(f"Command failed with return code {e.returncode}")
        print("STDOUT:", e.stdout)
        print("STDERR:", e.stderr)
        return False


def run_unit_tests(verbose=False, coverage=True):
    """Run unit tests only."""
    cmd = ['python', '-m', 'pytest', 'tests/unit/']
    
    if verbose:
        cmd.append('-v')
    
    if coverage:
        cmd.extend(['--cov=.', '--cov-report=term-missing'])
    
    cmd.extend(['-m', 'unit'])
    
    return run_command(cmd, "Unit Tests")


def run_integration_tests(verbose=False):
    """Run integration tests only."""
    cmd = ['python', '-m', 'pytest', 'tests/integration/']
    
    if verbose:
        cmd.append('-v')
    
    cmd.extend(['-m', 'integration'])
    
    return run_command(cmd, "Integration Tests")


def run_performance_tests(verbose=False):
    """Run performance tests only."""
    cmd = ['python', '-m', 'pytest', 'tests/', '-m', 'performance']
    
    if verbose:
        cmd.append('-v')
    
    return run_command(cmd, "Performance Tests")


def run_full_test_suite(verbose=False, parallel=False):
    """Run complete test suite with coverage."""
    cmd = ['python', '-m', 'pytest', 'tests/']
    
    if verbose:
        cmd.append('-v')
    
    if parallel:
        cmd.extend(['-n', 'auto'])
    
    cmd.extend([
        '--cov=.',
        '--cov-report=term-missing',
        '--cov-report=html:htmlcov',
        '--cov-fail-under=70'
    ])
    
    return run_command(cmd, "Full Test Suite with Coverage")


def run_quick_tests(verbose=False):
    """Run quick tests (excluding slow and integration tests)."""
    cmd = ['python', '-m', 'pytest', 'tests/', '-m', 'not slow and not integration']
    
    if verbose:
        cmd.append('-v')
    
    return run_command(cmd, "Quick Tests")


def run_database_tests(verbose=False):
    """Run database-related tests only."""
    cmd = ['python', '-m', 'pytest', 'tests/', '-m', 'database']
    
    if verbose:
        cmd.append('-v')
    
    return run_command(cmd, "Database Tests")


def run_api_tests(verbose=False):
    """Run API-related tests only."""
    cmd = ['python', '-m', 'pytest', 'tests/', '-m', 'api']
    
    if verbose:
        cmd.append('-v')
    
    return run_command(cmd, "API Tests")


def lint_code():
    """Run code linting."""
    commands = [
        (['python', '-m', 'flake8', '.', '--max-line-length=100', '--exclude=venv,htmlcov'], "Flake8 Linting"),
        (['python', '-m', 'black', '.', '--check', '--diff'], "Black Code Formatting Check"),
        (['python', '-m', 'isort', '.', '--check-only', '--diff'], "Import Sorting Check")
    ]
    
    all_passed = True
    for cmd, description in commands:
        try:
            if not run_command(cmd, description):
                all_passed = False
        except FileNotFoundError:
            print(f"Tool not found for {description}, skipping...")
    
    return all_passed


def format_code():
    """Format code with black and isort."""
    commands = [
        (['python', '-m', 'black', '.'], "Black Code Formatting"),
        (['python', '-m', 'isort', '.'], "Import Sorting")
    ]
    
    all_passed = True
    for cmd, description in commands:
        try:
            if not run_command(cmd, description):
                all_passed = False
        except FileNotFoundError:
            print(f"Tool not found for {description}, skipping...")
    
    return all_passed


def type_check():
    """Run type checking with mypy."""
    cmd = ['python', '-m', 'mypy', '.', '--ignore-missing-imports']
    
    try:
        return run_command(cmd, "Type Checking")
    except FileNotFoundError:
        print("MyPy not found, skipping type checking...")
        return True


def security_check():
    """Run security checks with bandit."""
    cmd = ['python', '-m', 'bandit', '-r', '.', '-x', 'tests,venv,htmlcov']
    
    try:
        return run_command(cmd, "Security Check")
    except FileNotFoundError:
        print("Bandit not found, skipping security check...")
        return True


def generate_test_report():
    """Generate comprehensive test report."""
    print("\n" + "="*60)
    print("GENERATING COMPREHENSIVE TEST REPORT")
    print("="*60)
    
    # Run full test suite with detailed reporting
    cmd = [
        'python', '-m', 'pytest', 'tests/',
        '--cov=.',
        '--cov-report=html:htmlcov',
        '--cov-report=xml:coverage.xml',
        '--junitxml=test_results.xml',
        '--html=test_report.html',
        '--self-contained-html',
        '-v'
    ]
    
    success = run_command(cmd, "Comprehensive Test Report Generation")
    
    if success:
        print("\nTest reports generated:")
        print("- HTML Coverage: htmlcov/index.html")
        print("- XML Coverage: coverage.xml") 
        print("- JUnit XML: test_results.xml")
        print("- HTML Report: test_report.html")
    
    return success


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='CryptoML Test Runner',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python tests/run_tests.py --unit                    # Run unit tests only
    python tests/run_tests.py --integration             # Run integration tests
    python tests/run_tests.py --performance             # Run performance tests
    python tests/run_tests.py --full                    # Run full test suite
    python tests/run_tests.py --quick                   # Run quick tests
    python tests/run_tests.py --lint                    # Run code linting
    python tests/run_tests.py --format                  # Format code
    python tests/run_tests.py --all                     # Run everything
    python tests/run_tests.py --report                  # Generate test report
        """
    )
    
    # Test type selection
    parser.add_argument('--unit', action='store_true', help='Run unit tests only')
    parser.add_argument('--integration', action='store_true', help='Run integration tests')
    parser.add_argument('--performance', action='store_true', help='Run performance tests')
    parser.add_argument('--full', action='store_true', help='Run full test suite')
    parser.add_argument('--quick', action='store_true', help='Run quick tests')
    parser.add_argument('--database', action='store_true', help='Run database tests')
    parser.add_argument('--api', action='store_true', help='Run API tests')
    
    # Code quality
    parser.add_argument('--lint', action='store_true', help='Run code linting')
    parser.add_argument('--format', action='store_true', help='Format code')
    parser.add_argument('--type-check', action='store_true', help='Run type checking')
    parser.add_argument('--security', action='store_true', help='Run security checks')
    
    # Comprehensive options
    parser.add_argument('--all', action='store_true', help='Run all tests and checks')
    parser.add_argument('--report', action='store_true', help='Generate comprehensive report')
    
    # Options
    parser.add_argument('-v', '--verbose', action='store_true', help='Verbose output')
    parser.add_argument('--parallel', action='store_true', help='Run tests in parallel')
    parser.add_argument('--no-coverage', action='store_true', help='Disable coverage reporting')
    
    args = parser.parse_args()
    
    # Set working directory to project root
    project_root = Path(__file__).parent.parent
    import os
    os.chdir(project_root)
    
    success = True
    
    if args.unit:
        success &= run_unit_tests(args.verbose, not args.no_coverage)
    
    if args.integration:
        success &= run_integration_tests(args.verbose)
    
    if args.performance:
        success &= run_performance_tests(args.verbose)
    
    if args.full:
        success &= run_full_test_suite(args.verbose, args.parallel)
    
    if args.quick:
        success &= run_quick_tests(args.verbose)
    
    if args.database:
        success &= run_database_tests(args.verbose)
    
    if args.api:
        success &= run_api_tests(args.verbose)
    
    if args.lint:
        success &= lint_code()
    
    if args.format:
        success &= format_code()
    
    if args.type_check:
        success &= type_check()
    
    if args.security:
        success &= security_check()
    
    if args.report:
        success &= generate_test_report()
    
    if args.all:
        print("\n" + "="*60)
        print("RUNNING COMPREHENSIVE TEST AND CODE QUALITY SUITE")
        print("="*60)
        
        success &= lint_code()
        success &= type_check()
        success &= security_check()
        success &= run_unit_tests(args.verbose, not args.no_coverage)
        success &= run_integration_tests(args.verbose)
        success &= run_performance_tests(args.verbose)
        success &= generate_test_report()
    
    # If no specific test was requested, run quick tests
    if not any([args.unit, args.integration, args.performance, args.full, 
               args.quick, args.database, args.api, args.lint, args.format, 
               args.type_check, args.security, args.report, args.all]):
        success &= run_quick_tests(args.verbose)
    
    # Final result
    print("\n" + "="*60)
    if success:
        print("✅ ALL TESTS AND CHECKS PASSED!")
    else:
        print("❌ SOME TESTS OR CHECKS FAILED!")
    print("="*60)
    
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()