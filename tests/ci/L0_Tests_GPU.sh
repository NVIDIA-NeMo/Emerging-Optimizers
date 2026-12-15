# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
export TORCH_COMPILE_DISABLE=1
export CUDA_VISIBLE_DEVICES=0
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0


mkdir -p test-results/tests/convergence

error=0
for fix_seed in 42 0xdeadbeef; do
    for test in `find tests -type f -name 'test_*' ! -name '*_cpu.py'`; do
        echo "Running $test with fixed seed $fix_seed"
        report_name="test-results/${test}_seed${fix_seed}.xml"
        coverage run -p --source=emerging_optimizers $test --device=cuda --seed="$fix_seed" -v -2 --xml_output_file="$report_name" || error=1
    done
done

fix_seed=0xace
for test in `find tests/convergence -type f -name '*_test.py'`; do
    echo "Running $test with fixed seed $fix_seed"
    report_name="test-results/${test}_seed${fix_seed}.xml"
    coverage run -p --source=emerging_optimizers $test --device=cuda --seed="$fix_seed" -v -2 --xml_output_file="$report_name" || error=1
done

# Touch torch.compile path
unset TORCH_COMPILE_DISABLE
python tests/test_row_normed_muon.py RowNormedMuonTest.test_default_medium_precision_update_is_close_to_reference --device=cuda --seed=42 -v -2 --xml_output_file=test-results/tests/test_row_normed_muon_compile.xml || error=1
TESTBRIDGE_TEST_ONLY=smoke python tests/test_shampoo.py --device=cuda --seed=42 -v -2 --xml_output_file=test-results/tests/test_shampoo_compile.xml || error=1
TESTBRIDGE_TEST_ONLY=smoke python tests/test_soap_v3.py --device=cuda --seed=42 -v -2 --xml_output_file=test-results/tests/test_soap_v3_compile.xml || error=1
TESTBRIDGE_TEST_ONLY=smoke python tests/contrib/test_muown.py --device=cuda --seed=42 -v -2 --xml_output_file=test-results/tests/test_muown_compile.xml || error=1

exit "${error}"
