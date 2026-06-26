#!/bin/bash
#SBATCH --output=gran_experiment_llamaFP16_h200_%j.out
#SBATCH --error=gran_experiment_llamaFP16_h200_%j.err
#SBATCH --partition=all             # Entramos por la cua pública 'all'
#SBATCH --nodelist=gpu01-h200       # Forzamos el nodo de la Nvidia H200
#SBATCH --mem-per-cpu=12gb          # 12GB por CPU x 16 cpus = 192GB RAM total
#SBATCH --cpus-per-gpu=16           # 16 núcleos de CPU asignados al proceso
#SBATCH --gpus=1                    # 1 GPU Nvidia H200 (141GB de VRAM al límite)
#SBATCH --time=01:00:00             # Máximo 1 hora obligatorio para la partición 'all'

# Forzar el modo offline absoluto para que trabaje 100% local en tu disco
export HF_HUB_OFFLINE=1

# Activar el entorno virtual de vLLM del proyecto en el CNAG
VENV_LIB="/scratch_isilon/projects/0018-gpt-unleashed/miniconda3/envs/vllm_env"
export LD_LIBRARY_PATH=$VENV_LIB/lib:$VENV_LIB/lib64:$LD_LIBRARY_PATH
export PYTHONPATH=$VENV_LIB/lib/python3.12/site-packages:$PYTHONPATH

# Ejecutar el intérprete de Python incrustado
$VENV_LIB/bin/python << 'EOF'
import json
import os
import time
from vllm import LLM, SamplingParams

# Ruta exacta del nuevo modelo gigante FP16 que acabas de descargar
model_path = "/home/ablancop/0018-gpt-unleashed/models/meta-llama-3.1-70b-instruct-fp16" 
job_id = os.environ.get('SLURM_JOB_ID', 'local')
output_dir = f"./results/llama31_FP16_h200_experiment_{job_id}"
output_metrics_file = f"{output_dir}/gran_experiment_metrics_llama_fp16.json"

os.makedirs(output_dir, exist_ok=True)

print("Iniciant vLLM amb Meta-Llama 3.1 70B en estat NATIU FP16 (A prop del límit de VRAM)...")
# PRUEBA DE FUEGO: Cargamos el modelo sin cuantización (original)
# Ajustamos gpu_memory_utilization al 95% para empaquetar los 140GB dentro de los 141GB de la H200.
llm = LLM(
    model=model_path,
    quantization=None,              # SIN CUANTIZACIÓN: Precisión pura FP16
    max_model_len=4096,
    max_num_seqs=20,                # Batching masivo de los 20 logs en paralelo
    gpu_memory_utilization=0.95,    # Forzamos la VRAM al 95% de su capacidad física
    tensor_parallel_size=1,         # Intentamos mono-GPU pura aprovechando la H200
    trust_remote_code=True,
    revision=None
)

# DATASET TEST 1: Tus 20 logs de control homologados
logs_test1 = [
    "2026-04-16 17:27:30.509 WARN [amd_linux.go:58] drivers error=\"amdgpu version file missing\" device_id 0x7448 vram_used=40.5GiB temperature=65c",
    "2026-05-01 10:00:01 INFO [system.py:12] connection established device_id 0x1122 vram_used=1.2GiB temperature=45c",
    "2026-05-02 12:30:45 ERR [gpu_monitor.cpp:90] critical failure device_id 0x9999 vram_used=80.0GiB temperature=95c",
    "2026-05-03 08:15:22 WARN [conn_manager.py:44] database timeout retry device_id 0x4455 vram_used=12.4GiB temperature=55c",
    "2026-05-04 14:22:10 INFO [auth.go:101] user logged in successfully device_id 0x5566 vram_used=2.1GiB temperature=40c",
    "2026-05-05 23:59:59 CRIT [kernel.c:1200] out of memory killed process device_id 0x0001 vram_used=47.8GiB temperature=88c",
    "2026-05-06 06:45:11 INFO [scheduler.py:213] jobs allocation optimized device_id 0x8877 vram_used=33.1GiB temperature=62c",
    "2026-05-07 11:30:00 WARN [disk_io.cpp:34] high latency detected device_id 0x3322 vram_used=15.9GiB temperature=50c",
    "2026-05-08 16:55:43 ERR [network.go:88] packet drop threshold exceeded device_id 0x6655 vram_used=8.5GiB temperature=48c",
    "2026-05-09 21:10:19 INFO [cleaner.py:50] cache cleared successfully device_id 0x1111 vram_used=0.5GiB temperature=38c",
    "2026-05-10 03:05:55 WARN [fan_control.c:72] RPM lower than expected device_id 0x2233 vram_used=42.0GiB temperature=79c",
    "2026-05-11 09:40:12 INFO [api_router.go:15] endpoint health check passed device_id 0x9988 vram_used=4.3GiB temperature=44c",
    "2026-05-12 13:12:34 ERR [process_manager.py:80] zombie process detected device_id 0x7766 vram_used=19.2GiB temperature=58c",
    "2026-05-13 18:25:01 INFO [backup.sh:3] backup synchronization done device_id 0x5544 vram_used=25.0GiB temperature=60c",
    "2026-05-14 07:50:44 WARN [power_supply.cpp:11] voltage fluctuation registered device_id 0x1234 vram_used=38.3GiB temperature=71c",
    "2026-05-15 12:01:15 CRIT [thermal_throttle.c:99] overheating prevention active device_id 0x4321 vram_used=45.1GiB temperature=92c",
    "2026-05-16 15:35:29 INFO [docker_daemon.go:412] container started deployment_id device_id 0x8899 vram_used=14.7GiB temperature=53c",
    "2026-05-17 20:44:02 WARN [nvlink_status.cpp:25] bandwidth degraded link 2 device_id 0x6677 vram_used=41.9GiB temperature=67c",
    "2026-05-18 10:18:50 ERR [security_audit.py:114] unauthorized access attempt device_id 0x0018 vram_used=3.0GiB temperature=42c",
    "2026-05-18 19:00:11 INFO [benchmark.cu:88] execution finished metrics saved device_id 0x9900 vram_used=40.0GiB temperature=66c"
]

# PROMPTS HOMOLOGADOS CON TAGS NATIVOS DE LLAMA 3.1
prompts_rest = {
    "Test2_UnitTesting": ("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\nYou are an expert Python developer and QA engineer.<|eot_id|><|start_header_id|>user<|end_header_id|>\nProvide comprehensive unit tests using the 'unittest' framework for the following Python function. Include edge cases like empty lists, missing keys, and invalid types.\nFunction:\ndef filter_genomic_reads(reads, threshold=20):\n    if not isinstance(reads, list):\n        raise ValueError('Input must be a list of dictionaries')\n    filtered_results = []\n    for read in reads:\n        scores = read.get('quality_scores', [])\n        if not scores:\n            continue\n        avg_quality = sum(scores) / len(scores)\n        if avg_quality >= threshold:\n            read['passed'] = True\n            read['avg_quality'] = round(avg_quality, 2)\n            filtered_results.append(read)\n    return filtered_results\nAnswer ONLY with the Python code for the tests, wrapped inside a standard code block.\n<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n", "py"),

    "Test3_SQLQueries": ("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\nYou are an expert database administrator and SQL developer.<|eot_id|><|start_header_id|>user<|end_header_id|>\nGiven the following SQL schema:\nTable: users (id, name, email, created_at)\nTable: orders (id, user_id, product_name, amount, status, order_date)\nTable: inventory (id, product_name, stock_count, price)\nWrite a PostgreSQL query to find the names and emails of users who have spent more than $500 in total on orders that are currently 'completed', joining with the inventory table to ensure the products are still in stock.\nAnswer ONLY with the SQL code inside a clean standard code block, no markdown formatting out of it.\n<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n", "sql"),

    "Test4_CodeOptimization": ("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\nYou are an expert software engineer specialized in high-performance computing and Python optimization.<|eot_id|><|start_header_id|>user<|end_header_id|>\nRefactor and optimize the following Python function to improve its execution time and reduce memory complexity. Use efficient structures like vectorization, list comprehensions, or built-in functions where appropriate.\nFunction to optimize:\ndef calculate_pairwise_distances(points):\n    distances = []\n    for i in range(len(points)):\n        row = []\n        for j in range(len(points)):\n            x1, y1 = points[i]\n            x2, y2 = points[j]\n            dist = ((x1 - x2)**2 + (y1 - y2)**2)**0.5\n            row.append(dist)\n        distances.append(row)\n    return distances\nAnswer ONLY with the optimized Python code, wrapped inside a standard code block.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n", "py")
}

sampling_params = SamplingParams(temperature=0, max_tokens=256)
experiment_results = {}

print("\n>>> Executing Benchmark: Test1_DataExtraction (20 logs x 10 runs)")
experiment_results["Test1_DataExtraction"] = []
test1_dir = f"{output_dir}/Test1_DataExtraction"
os.makedirs(test1_dir, exist_ok=True)

for iteration in range(1, 11):
    print(f"    -> Run {iteration}/10...")
    run_data_list = []
    prompts_batch = []

    for log_text in logs_test1:
        prompt_t1 = f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\nYou are a helpful assistant.<|eot_id|><|start_header_id|>user<|end_header_id|>\nExtract the following fields from this log into a valid JSON object: timestamp, level, file, error_message, device_id, vram_used. Return ONLY the raw JSON text, without markdown format. Log data: {log_text}\n<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n"
        prompts_batch.append(prompt_t1)

    # PROCESAMIENTO PARALELO EN LOTES (BATCHING AL MÁXIMO NIVEL DE ENTRADA)
    start_time = time.time()
    outputs = llm.generate(prompts_batch, sampling_params)
    end_time = time.time()
    total_batch_time = end_time - start_time

    for l_idx, request_output in enumerate(outputs):
        generated_text = request_output.outputs[0].text.strip()
        clean_text = generated_text.replace("```json", "").replace("```", "").strip()

        try:
            json_obj = json.loads(clean_text)
        except:
            json_obj = clean_text

        p_tokens = len(request_output.prompt_token_ids)
        c_tokens = len(request_output.outputs[0].token_ids)

        run_data_list.append({
            "log_index": l_idx + 1,
            "time_seconds": round(total_batch_time / 20, 3),
            "prompt_tokens": p_tokens,
            "completion_tokens": c_tokens,
            "extracted_data": json_obj
        })

    with open(f"{test1_dir}/run_{iteration}.json", 'w', encoding='utf-8') as rf:
        json.dump(run_data_list, rf, ensure_ascii=False, indent=4)

    experiment_results["Test1_DataExtraction"].append({
        "run": iteration,
        "total_time_seconds": round(total_batch_time, 3),
        "saved_file": f"{test1_dir}/run_{iteration}.json"
    })

# TESTS MULTITASCA 2, 3 Y 4
for test_name, (prompt_text, ext) in prompts_rest.items():
    print(f"\n>>> Executing Benchmark: {test_name}")
    experiment_results[test_name] = []
    test_dir = f"{output_dir}/{test_name}"
    os.makedirs(test_dir, exist_ok=True)

    for iteration in range(1, 11):
        start_time = time.time()
        outputs = llm.generate([prompt_text], sampling_params)
        end_time = time.time()

        request_output = outputs[0]
        generated_text = request_output.outputs[0].text.strip()

        clean_text = generated_text
        for tag in ["```python", "```sql", "```"]:
            clean_text = clean_text.replace(tag, "")
        clean_text = clean_text.strip()

        run_file_path = f"{test_dir}/run_{iteration}.{ext}"
        with open(run_file_path, 'w', encoding='utf-8') as rf:
            rf.write(clean_text)

        p_tokens = len(request_output.prompt_token_ids)
        c_tokens = len(request_output.outputs[0].token_ids)
        execution_time = end_time - start_time
        tokens_per_second = c_tokens / execution_time if execution_time > 0 else 0

        experiment_results[test_name].append({
            "run": iteration,
            "time_seconds": round(execution_time, 3),
            "prompt_tokens": p_tokens,
            "completion_tokens": c_tokens,
            "tokens_per_second": round(tokens_per_second, 2),
            "saved_file": run_file_path
        })

with open(output_metrics_file, 'w', encoding='utf-8') as f:
    json.dump(experiment_results, f, ensure_ascii=False, indent=4)

print("\nExperiment completat amb èxit per a Llama 3.1 70B FP16 a la H200!")
EOF