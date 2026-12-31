"""
Generates a dataset on a single local machine (single GPU).
- Keeps the core data collection logic: generate start_files -> launch CARLA -> run leaderboard evaluator -> save data/results.
- Removes all SLURM-specific logic (sbatch/squeue/scancel/partition/max_num_jobs).
- Runs routes sequentially, and retries crashed/failed routes up to N times.
Best run inside tmux.
"""

from datetime import datetime
import os
import subprocess
import time
import glob
import json
from pathlib import Path
import random
import re
import xml.etree.ElementTree as ET

DEBUG = True   # For debug

def make_bash(code_dir, route_file_number, agent_name, route_file, ckeckpoint_endpoint, save_pth, seed, carla_root, town, repetition):
    print(f"[Debug] Writing ...")
    save_slurm = save_pth.replace("data/", "slurm/")
    jobfile = f"{save_slurm}/run_files/start_files/{route_file_number}_Rep{repetition}.sh"
    Path(jobfile).parent.mkdir(parents=True, exist_ok=True)
    print(f"[Debug] Bash file = {jobfile}")

    run_command = "python leaderboard/leaderboard/leaderboard_evaluator_local.py --port=${FREE_WORLD_PORT} \
        --traffic-manager-port=${TM_PORT} --traffic-manager-seed=${TM_SEED} --routes=${ROUTES} --repetitions=${REPETITIONS} \
            --track=${CHALLENGE_TRACK_CODENAME} --checkpoint=${CHECKPOINT_ENDPOINT} --agent=${TEAM_AGENT} \
                --agent-config=${TEAM_CONFIG} --debug=0 --resume=${RESUME} --timeout=600"

    qsub_template = f"""#!/bin/bash


set -e

export SCENARIO_RUNNER_ROOT={code_dir}/scenario_runner_autopilot
export LEADERBOARD_ROOT={code_dir}/leaderboard_autopilot

# carla
export CARLA_ROOT={carla_root}
export CARLA_SERVER={carla_root}/CarlaUE4.sh
export PYTHONPATH=$PYTHONPATH:{carla_root}/PythonAPI/carla
export PYTHONPATH=$PYTHONPATH:leaderboard_autopilot
export PYTHONPATH=$PYTHONPATH:scenario_runner_autopilot

export REPETITIONS=1
export DEBUG_CHALLENGE=0
export TEAM_AGENT={agent_name}
export CHALLENGE_TRACK_CODENAME=MAP
export ROUTES={route_file}
export TOWN={town}
export REPETITION={repetition}
export TM_SEED={seed}

export CHECKPOINT_ENDPOINT={ckeckpoint_endpoint}
export TEAM_CONFIG={route_file}
export RESUME=1
export DATAGEN=1
export SAVE_PATH={save_pth}

echo "Start python"

export FREE_STREAMING_PORT=$1
export FREE_WORLD_PORT=$2
export TM_PORT=$3

echo "FREE_STREAMING_PORT: $FREE_STREAMING_PORT"
echo "FREE_WORLD_PORT: $FREE_WORLD_PORT"
echo "TM_PORT: $TM_PORT"

# --- Ensure CARLA is killed on exit (Ctrl+C / error / normal exit) ---
cleanup() {{
  echo "[CLEANUP] killing CARLA pid=$CARLA_PID ..."
  kill -INT $CARLA_PID 2>/dev/null || true
  sleep 2
  kill -KILL $CARLA_PID 2>/dev/null || true
}}
trap cleanup EXIT
# -------------------------------------------------------------------------------

# Without GUI
bash {carla_root}/CarlaUE4.sh --world-port=$FREE_WORLD_PORT -RenderOffScreen -nosound -graphicsadapter=0 -carla-streaming-port=$FREE_STREAMING_PORT &
# With GUI
# bash {carla_root}/CarlaUE4.sh --world-port=$FREE_WORLD_PORT -quality-level=Low -carla-streaming-port=$FREE_STREAMING_PORT &
CARLA_PID=$!

# Give CARLA time to boot, No data is recorded during this period.
sleep 60

{run_command}
"""
    with open(jobfile, "w", encoding="utf-8") as f:
        f.write(qsub_template)

    os.chmod(jobfile, 0o755)
    print(f"[Debug] Success.")
    return jobfile


def pick_free_port(start, end):
    """
    Pick a free TCP port in [start, end]. Uses 'ss' (Linux).
    """
    cmd = (
        f"comm -23 <(seq {start} {end} | sort) "
        f"<(ss -Htan | awk '{{print $4}}' | cut -d':' -f2 | sort -u) "
        f"| shuf | head -n 1"
    )
    out = subprocess.check_output(["bash", "-lc", cmd]).decode("utf-8").strip()
    if not out:
        raise RuntimeError(f"No free port found in range [{start},{end}]")
    return int(out)


def evaluate_result_ok(result_file):
    """
    Mimic original 'finished or need_resubmit' logic.
    Returns True if result indicates a successful run; False otherwise.
    """
    if not os.path.exists(result_file):
        return False
    try:
        with open(result_file, "r", encoding="utf-8") as f:
            evaluation_data = json.load(f)
        progress = evaluation_data["_checkpoint"]["progress"]
        if len(progress) < 2 or progress[0] < progress[1]:
            return False

        for record in evaluation_data["_checkpoint"]["records"]:
            if record["scores"]["score_route"] <= 1e-11:
                return False
            status = record.get("status", "")
            if status in [
                "Failed - Agent couldn't be set up",
                "Failed",
                "Failed - Simulation crashed",
                "Failed - Agent crashed",
            ]:
                return False
        return True
    except Exception:
        return False


def run_one_route(start_sh, log_dir, route_id, repetition, timeout_hours=4):
    """
    Run start_sh locally: bash start_sh streaming_port world_port tm_port
    Capture stdout/stderr to log files.

    Always cleanup CARLA by killing world_port in a finally block,
    even when KeyboardInterrupt happens (Ctrl+C).
    """
    os.makedirs(log_dir, exist_ok=True)
    out_log = os.path.join(log_dir, f"local_out_{route_id}_Rep{repetition}.log")
    err_log = os.path.join(log_dir, f"local_err_{route_id}_Rep{repetition}.log")

    streaming_port = pick_free_port(10000, 10400)
    world_port = pick_free_port(20000, 20400)
    tm_port = pick_free_port(30000, 30400)

    cmd = ["bash", start_sh, str(streaming_port), str(world_port), str(tm_port)]
    print(f"[RUN] {' '.join(cmd)}")
    print(f"[LOG] out={out_log}")
    print(f"[LOG] err={err_log}")

    try:
        with open(out_log, "w", encoding="utf-8") as fo, open(err_log, "w", encoding="utf-8") as fe:
            try:
                subprocess.run(
                    cmd,
                    stdout=fo,
                    stderr=fe,
                    check=False,
                    timeout=timeout_hours * 3600,
                )
            except subprocess.TimeoutExpired:
                fe.write(f"\n[TIMEOUT] exceeded {timeout_hours} hours\n")
            except KeyboardInterrupt:
                fe.write("\n[INTERRUPT] KeyboardInterrupt (Ctrl+C)\n")
                # re-raise so main can stop immediately
                raise
    finally:
        # best-effort cleanup: kill any process still holding the CARLA world port
        subprocess.run(
            ["bash", "-lc", f"fuser -k {world_port}/tcp >/dev/null 2>&1 || true"],
            check=False,
        )

    return out_log, err_log


# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":
    print("\n[Debug] Initializing...")
    repetitions = 1               # 重复收集的结束
    repetition_start = 0          # 重复收集的开始

    code_root   = r"/media/a/新加卷/simlingo_mine"                  # 修改位置1：项目根目录
    carla_root  = "/media/a/新加卷/carla/CARLA_0.9.15-dirty"                # 修改位置2：carla根目录
    root_folder = "/home/a/simlingo_mine/dataest/val/03255/"                    # 修改位置3：数据集存放的根目录4

    date = datetime.today().strftime("%Y_%m_%d_%H_%M_%S")             # 时间格式:年_月_日
    dataset_name = "simlingo_v2_" + date                              # 文件夹命名格式(示例): simlingo_v2_2026_02_27
    data_save_directory = root_folder + dataset_name                  # 收集数据集存放的位置: database/simlingo_v2_2026_02_27/

    route_folder = f"/home/a/simlingo_mine/routes"                   # 修改位置4：收集路线文件(.xml)存放的位置
    if not DEBUG:
        ####################### 加载多条收集路线 #######################
        routes_train = glob.glob(f"{route_folder}/mine_train/*.xml", recursive=True)     # 训练路线的 .xml 文件
        routes_val = glob.glob(f"{route_folder}/mine_val/*.xml", recursive=True)         # 验证/评估路线的 .xml 文件
        routes = routes_train + routes_val                                               # 用于收集数据的全部路线
        random.seed(120)
        random.shuffle(routes)
    else:  # true for debug
        ####################### 加载一条收集路线 #######################
        print("[Debug] There's only one route, which makes debugging easier ......")
        routes = ["/home/a/simlingo_mine/routes/mine_val/0325_5_zonghe.xml"]  # 修改位置5：收集路线文件(.xml)存放的位置

    if len(routes) == 0:
        raise RuntimeError(f"No route xml found under: {route_folder}")

    seed_counter = 1000000 * repetition_start - 1
    num_routes = len(routes)
    print(f"[Debug] Found {num_routes} routes.")

    # retry settings
    max_retries = 3
    timeout_hours = 4

    for repetition in range(repetition_start, repetitions):
        for idx, route in enumerate(routes, start=1):
            seed_counter += 1

            # 从路线 XML 中读取地图名称
            if not os.path.isfile(route):
                raise FileNotFoundError(f"Route XML not found: {route}")

            tree = ET.parse(route)
            route_elements = list(tree.getroot().iter("route"))

            if not route_elements:
                raise ValueError(f"No <route> element found: {route}")

            towns = {elem.attrib.get("town") for elem in route_elements}

            if len(towns) != 1 or None in towns:
                raise ValueError(
                    f"Inconsistent or missing town in route XML: {route}, towns={towns}"
                )

            town = towns.pop()
            print(f"[Debug] Town from XML = {town}")


            #scenario_type = route.split("/")[-5:-1]
            #scenario_type = "/".join(scenario_type)
            scenario_type = Path(route).parent.name
            routefile_number = Path(route).stem  # e.g., 22_0

            ckpt_endpoint = f"{data_save_directory}/results/{scenario_type}/{routefile_number}_result.json"
            save_path = f"{data_save_directory}/data/{scenario_type}"
            Path(save_path).mkdir(parents=True, exist_ok=True)
            print(f"[Debug] Ckpt save path = {ckpt_endpoint}")
            print(f"[Debug] Data save path = {save_path}")

            agent = f"{code_root}/team_code/data_agent.py"
            # print(f"[Debug] Agent = {agent}")

            # logs folder (keep the same slurm-like structure for compatibility)
            save_slurm = save_path.replace("data/", "slurm/")
            logs_dir = f"{save_slurm}/run_files/logs"
            Path(logs_dir).mkdir(parents=True, exist_ok=True)
            print(f"[Debug] Slurm logs dir = {logs_dir}")
            print(f"[Debug] Success.")

            print("\n[Debug] Bash file ...")
            print(f"[Debug] Make bash for {route}\n"
                   "        # 项目地址\n"
                  f"        code_root = {code_root}\n"
                   "        # 数据采集路线的数量\n"
                  f"        routefile_number = {routefile_number}\n"
                   "        # 代理\n"
                  f"        agent = {agent}\n"
                   "        # 当前数据采集路线\n"
                  f"        route = {route}\n"
                   "        # 路线运行结果文件\n"
                  f"        ckpt_endpoint = {ckpt_endpoint}\n"
                   "        # 采集数据的存放目录！！！\n"
                  f"        save_path = {save_path}\n"
                   "        # 计数器\n"
                  f"        seed_counter = {seed_counter}\n"
                   "        # carla目录位置\n"
                  f"        carla_root = {carla_root}\n"
                   "        # 当前路线来自哪个城镇\n"
                  f"        town = {town}\n"
                   "        # 当前重复采集次数/需要重复采集总次数\n"
                  f"        repetition = {repetition+1} / {repetitions}"
                  )
            start_sh = make_bash(
                code_root, routefile_number, agent, route,
                ckpt_endpoint, save_path, seed_counter, carla_root, town, repetition
            )

            print(f"\n[{idx}/{num_routes}] Route={routefile_number} Town={town}")
            ok = False

            for attempt in range(max_retries):
                if attempt > 0:
                    stamp = int(time.time())
                    arch = os.path.join(logs_dir, f"retry_{routefile_number}_t{stamp}")
                    os.makedirs(arch, exist_ok=True)
                    subprocess.run(
                        ["bash", "-lc", f"mv {logs_dir}/local_*_{routefile_number}_Rep{repetition}.log {arch}/ 2>/dev/null || true"],
                        check=False
                    )

                try:
                    out_log, err_log = run_one_route(
                        start_sh, logs_dir, routefile_number, repetition, timeout_hours=timeout_hours
                    )
                except KeyboardInterrupt:
                    print("\n[STOP] KeyboardInterrupt received. Exiting now.")
                    raise

                ok = evaluate_result_ok(ckpt_endpoint)
                print(f"[RESULT] ok={ok} result_file={ckpt_endpoint}")
                if ok:
                    break
                else:
                    print(f"[RETRY] {routefile_number} attempt {attempt+1}/{max_retries} failed. Logs: {out_log}, {err_log}")
                    time.sleep(5)

            if not ok:
                print(f"[GIVE UP] {routefile_number} failed after {max_retries} attempts. Continue next route.")