"""Pinned-source patch and host planner checks; no claim of CUDA verification."""

import gzip
import hashlib
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / 'tests/fixtures/flashinfer-cooperative'
PATCH = ROOT / 'patches/flashinfer-cooperative-grid.patch'
HASHES = {'scheduler.cuh': '8ced9abd999c58a102320e75fcbd960c0cd68661e257287578fb3383d3246556', 'persistent.cuh': '26b398b96a5e8a93bd00ec3322b6b6e20878680c6f14ca07c80fb233ae909de2'}


@pytest.fixture
def patched_headers(tmp_path):
    headers = tmp_path / 'include/flashinfer/attention'
    headers.mkdir(parents=True)
    originals = {}
    for name, digest in HASHES.items():
        data = gzip.decompress((FIXTURES / (name + '.gz')).read_bytes())
        assert hashlib.sha256(data).hexdigest() == digest
        (headers / name).write_bytes(data)
        originals[name] = data
    subprocess.run(['git', 'apply', '--check', str(PATCH)], cwd=tmp_path, check=True)
    subprocess.run(['git', 'apply', str(PATCH)], cwd=tmp_path, check=True)
    return headers, originals


def test_exact_pinned_patch_applies_and_reverse_check_is_idempotent(patched_headers):
    headers, originals = patched_headers
    root = headers.parents[2]
    subprocess.run(['git', 'apply', '--reverse', '--check', str(PATCH)], cwd=root, check=True)
    subprocess.run(['git', 'apply', '--reverse', str(PATCH)], cwd=root, check=True)
    for name, data in originals.items():
        assert (headers / name).read_bytes() == data


def test_actual_patched_host_logic_respects_ada_and_hopper_residency(patched_headers, tmp_path):
    compiler = shutil.which('c++')
    if compiler is None:
        pytest.skip('requires a host C++ compiler; no CUDA compiler required')
    headers, _ = patched_headers
    scheduler = (headers / 'scheduler.cuh').read_text()
    start = scheduler.index('  int num_sm = 0;', scheduler.index('inline cudaError_t TwoStageHolisticPlan'))
    end = scheduler.index('  // step 0.', start)
    planning = scheduler[start:end]
    persistent = (headers / 'persistent.cuh').read_text()
    start = persistent.index('template <typename Kernel>\ninline cudaError_t CheckPersistentCooperativeGrid')
    end = persistent.index('\nusing cp_async::PrefetchMode;', start)
    checking = persistent[start:end]
    source = '''#include <cassert>
#include <cstdint>
#include <cstdio>
using cudaError_t = int;
constexpr int cudaSuccess=0, cudaErrorCooperativeLaunchTooLarge=720;
constexpr int cudaDevAttrMultiProcessorCount=1, cudaDevAttrComputeCapabilityMajor=2;
int sms=142, major=8, active=1;
int cudaGetDevice(int* p) {*p=0; return 0;}
int cudaDeviceGetAttribute(int* p,int attr,int) {*p=attr==1?sms:major; return 0;}
template<class T> int cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* p,T,unsigned,size_t) {*p=active; return 0;}
#define FLASHINFER_CUDA_CALL(call) do { int code=(call); if(code) return code; } while(0)
''' + checking + '''
int planned_blocks(uint32_t head_dim) {
  uint32_t num_qo_heads=16, num_kv_heads=8;
''' + planning + '''
  return num_sm;
}
void kernel() {}
int main() {
  assert(planned_blocks(128)==142); // L40S: one worker per SM, before task distribution
  assert(CheckPersistentCooperativeGrid(kernel,1,142,128,65536)==0);
  assert(CheckPersistentCooperativeGrid(kernel,1,284,128,65536)==720);
  sms=132; major=9; active=2;
  assert(planned_blocks(128)==264); // preserve Hopper's original plan
  assert(CheckPersistentCooperativeGrid(kernel,1,264,128,65536)==0);
  assert(planned_blocks(256)==132); // preserve the original large-head restriction
}
'''
    program = tmp_path / 'check.cpp'
    executable = tmp_path / 'check'
    program.write_text(source)
    subprocess.run([compiler, '-std=c++17', str(program), '-o', str(executable)], check=True)
    subprocess.run([str(executable)], check=True)
