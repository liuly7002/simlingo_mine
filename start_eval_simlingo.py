#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Local MineVLA evaluation launcher, adapted from start_eval_simlingo.py.
The repository's Bench2Drive evaluator starts CARLA itself; no SLURM or extra
server is launched here. All settings are at the top of this file.
"""
import csv
import hashlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
from threading import Event

from minevla_experiments import EXPERIMENTS, selected_experiment

# ========================== 修改配置 ==========================
REPO_ROOT = Path(__file__).resolve().parent  # 将本文件放在 simlingo_mine 根目录
CARLA_ROOT = Path('/media/kemove/新加卷/carla/CARLA_0.9.15-dirty')
# Fill each new ablation's best validation-loss checkpoint ONCE after training.
# The full-model entry is the existing trained baseline. Update it if retraining.
CHECKPOINTS = {
    'minevla': Path('/media/kemove/8T/ll/2/outputs/2026_12_28_18_15_07_minevla_seed_9876/checkpoints/epoch-08.ckpt'),
    'minevla_no_bev': None,
    'minevla_no_scene': None,
}
# Derived by configure_experiment(); do not edit these.
EXPERIMENT = None
CHECKPOINT = None
RUN_NAME = None
EXPECTED_SCENE = None
EXPECTED_BEV = None
AGENT = REPO_ROOT / 'team_code/agent_minevla.py'
# 矿区验证路线目录（用户确认包含 22 个 XML 文件）。
ROUTE_DIR = Path('/media/kemove/8T/ll/2/datasets/routes/mine_val')
ROUTE_XML = None  # 全量评估
MAX_ROUTES = None  # 全部路线
SEEDS = (1,)     # Traffic Manager seed；重复实验可设 (1, 2, 3)
OUTPUT_ROOT = Path('/media/kemove/8T/ll/2/outputs/minevla_closed_loop')
# (CUDA 物理 GPU 索引, CARLA graphicsadapter 索引)。使用 GPU 0、1、2。
GPU_SLOTS = ((0, 0), (1, 1), (2, 2))
# 确认 CUDA 和 Vulkan 编号对应、单卡显存足够后，可设 ((0,0),(1,1),(2,2),(3,3))。
MAX_ATTEMPTS = 2  # 总尝试次数（只重试程序/仿真故障，不重试正常驾驶失败）
SKIP_COMPLETED = True
CLIENT_TIMEOUT_S = 600
JOB_TIMEOUT_HOURS = 8  # 每条路线的实际运行时长上限；0 为不限时
RPC_PORT_START = 20000
TM_PORT_START = 30000
PORT_SLOT_STRIDE = 100
POLL_SECONDS = 2
# 复用已提交的矿区采集源文件，不直接切换整个 Leaderboard/ScenarioRunner。
COLLECTION_REVISION = '556714b03d01bd63d19d61b41e93684d95cf5330'
COLLECTION_SOURCES = {
    'leaderboard_autopilot/leaderboard/scenarios/route_scenario.py':
        'c17af92000c61cb517d70cec161e974795b615e4',
    'scenario_runner_autopilot/srunner/scenarios/background_activity.py':
        'b03b8b15b9b2edd6bf77a089800e0b7af2b1a22d',
}
# ===============================================================

STOP = Event()
FAILURE_MARKERS = ('simulation crashed', 'agent crashed', "agent couldn't be set up",
                   'agent could not be set up', "agent's sensors were invalid",
                   'sensor configuration invalid', 'tickruntime')


def atomic_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    os.replace(str(tmp), str(path))


def read_json(path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def file_digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def safe_name(s):
    return re.sub(r'[^\w.-]+', '_', str(s), flags=re.UNICODE).strip('._') or 'route'


def discover_routes():
    if ROUTE_XML is not None:
        files = [Path(ROUTE_XML).expanduser().resolve()]
    else:
        root = Path(ROUTE_DIR).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError('矿区评估路线目录不存在，请修改 ROUTE_DIR 或 ROUTE_XML: {}'.format(root))
        files = sorted(root.rglob('*.xml'))
    if not files:
        raise RuntimeError('没有找到评估路线 XML')
    jobs = []
    for path in files:
        root = ET.parse(path).getroot()
        routes = list(root.iter('route'))
        if not routes:
            raise ValueError('XML 中没有 <route>: {}'.format(path))
        ids = set()
        digest = file_digest(path)
        for route in routes:
            rid = route.get('id', '')
            if not rid.isdigit() or rid in ids or not route.get('town'):
                raise ValueError('Bench2Drive 需要唯一数字 route id 和 town: {} id={}'.format(path, rid))
            ids.add(rid)
            wp = route.find('waypoints')
            if wp is None or len(list(wp.iter('position'))) < 2:
                raise ValueError('缺少至少两个 waypoints/position: {} id={}'.format(path, rid))
            for pos in wp.iter('position'):
                for axis in ('x', 'y', 'z'):
                    float(pos.attrib[axis])
            scenarios = route.find('scenarios')
            # An empty <scenarios /> is a valid ordinary mining route.
            # The patched evaluator uses NoScenario only as a statistics/name label.
            if scenarios is None:
                raise ValueError('缺少 <scenarios> 节点（允许空节点 <scenarios />）: {} id={}'.format(path, rid))
            ident = hashlib.sha256(str(path).encode('utf-8')).hexdigest()[:10]
            jobs.append(dict(xml=str(path), route_id=rid, town=route.get('town'),
                             xml_sha256=digest, key='{}_r{}_{}'.format(safe_name(path.stem), rid, ident)))
    if MAX_ROUTES is not None:
        if MAX_ROUTES < 1:
            raise ValueError('MAX_ROUTES must be positive or None')
        jobs = jobs[:MAX_ROUTES]
    return [dict(j, seed=int(seed)) for seed in SEEDS for j in jobs]


def configure_experiment():
    global EXPERIMENT, CHECKPOINT, RUN_NAME, EXPECTED_SCENE, EXPECTED_BEV
    EXPERIMENT = selected_experiment()
    EXPECTED_SCENE, EXPECTED_BEV, RUN_NAME = EXPERIMENTS[EXPERIMENT]
    value = CHECKPOINTS.get(EXPERIMENT)
    if value is None:
        raise ValueError('请先完成 {} 训练，在本脚本 CHECKPOINTS 填写该实验最佳 .ckpt 路径'.format(EXPERIMENT))
    CHECKPOINT = Path(value).expanduser().resolve()
    if CHECKPOINT.suffix != '.ckpt':
        raise ValueError('CHECKPOINTS[{}] must point to a .ckpt'.format(EXPERIMENT))
    print('[EXPERIMENT] {} scene={} bev={}'.format(EXPERIMENT, EXPECTED_SCENE, EXPECTED_BEV), flush=True)


def validate_checkpoint_config(cfg):
    from omegaconf import OmegaConf
    training_cfg = OmegaConf.load(str(cfg))
    if (training_cfg.model._target_ != 'simlingo_training.models.minevla.MineVLAModel'
            or training_cfg.model.mine_bev_enabled is not EXPECTED_BEV
            or training_cfg.data_module.base_dataset.mine_bev_enabled is not EXPECTED_BEV
            or training_cfg.model.scene_encoder_enabled is not EXPECTED_SCENE):
        raise ValueError('Checkpoint config does not match {} (scene={}, bev={}): {}'.format(
            EXPERIMENT, EXPECTED_SCENE, EXPECTED_BEV, cfg))
    metadata_checkpoint = Path(str(training_cfg.model.scene_encoder_checkpoint)).expanduser().resolve()
    if not metadata_checkpoint.is_file():
        raise FileNotFoundError('Missing original ego-state normalization metadata: {}'.format(metadata_checkpoint))
    return metadata_checkpoint


def preflight():
    configure_experiment()
    evaluator = REPO_ROOT / 'Bench2Drive/leaderboard/leaderboard/leaderboard_evaluator.py'
    cfg = CHECKPOINT.parent.parent / '.hydra/config.yaml'
    for path in (CARLA_ROOT / 'CarlaUE4.sh', evaluator, AGENT,
                 REPO_ROOT / 'team_code/minevla_inference.py',
                 REPO_ROOT / 'team_code/minevla_environment.py',
                 REPO_ROOT / 'team_code/agent_simlingo.py',
                 REPO_ROOT / 'team_code/__init__.py', CHECKPOINT, cfg,
                 REPO_ROOT / 'leaderboard/data/weather.xml'):
        if not path.is_file():
            raise FileNotFoundError(str(path))
    # Validate the actual saved architecture before CARLA starts. Runtime also loads strict=True.
    validate_checkpoint_config(cfg)
    # Require the matching evaluator revision, otherwise empty scenarios fail after CARLA startup.
    evaluator_text = evaluator.read_text(encoding='utf-8')
    if ('MINEVLA_EMPTY_SCENARIOS_SUPPORTED = True' not in evaluator_text or
            'MINEVLA_MINING_ENVIRONMENT_SUPPORTED = True' not in evaluator_text):
        raise RuntimeError('请恢复原 MineVLA 矿区评估器（Git 4a8771f），该消融包不修改评估器')
    # The ZIP intentionally reuses the user's existing mining collection source.
    # Require the precise audited Git blobs (does not require git executable).
    for rel, expected in COLLECTION_SOURCES.items():
        path = REPO_ROOT / rel
        if not path.is_file():
            raise FileNotFoundError('缺少矿区采集源码 {}，请同步 Git 提交 {}'.format(path,COLLECTION_REVISION))
        data = path.read_bytes()
        actual = hashlib.sha1(('blob {}\0'.format(len(data))).encode('ascii') + data).hexdigest()
        if actual != expected:
            raise RuntimeError('矿区采集源码版本不一致: {}\n请同步提交 {} 中的该文件，再进行评估。\nexpected={} actual={}'.format(path,COLLECTION_REVISION,expected,actual))
    print('[MINE ENV] audited collection source files verified: '+COLLECTION_REVISION,flush=True)
    # B2D evaluator builds its CARLA launch command with shell=True and no quoting.
    if re.search(r'[\s\'"`$;&|<>\\]', str(CARLA_ROOT)):
        raise ValueError('当前原始 evaluator 不支持 CARLA_ROOT 中空格或 shell 特殊字符。请使用无空格的路径/符号链接。中文路径可以使用。')
    if not GPU_SLOTS or len({x[0] for x in GPU_SLOTS}) != len(GPU_SLOTS) or len({x[1] for x in GPU_SLOTS}) != len(GPU_SLOTS):
        raise ValueError('GPU_SLOTS must use distinct CUDA and graphicsadapter indices')
    if not SEEDS or len(set(SEEDS)) != len(SEEDS) or MAX_ATTEMPTS < 1:
        raise ValueError('Invalid seeds or retry count')
    if PORT_SLOT_STRIDE < 10 or max(RPC_PORT_START, TM_PORT_START) + len(GPU_SLOTS)*PORT_SLOT_STRIDE >= 65535:
        raise ValueError('Invalid port ranges')
    if abs(RPC_PORT_START - TM_PORT_START) < len(GPU_SLOTS)*PORT_SLOT_STRIDE:
        raise ValueError('RPC/TM port ranges overlap')
    return evaluator, cfg


def make_env(job, slot, save_path):
    gpu, adapter = GPU_SLOTS[slot]
    env = os.environ.copy()
    env.update(CARLA_ROOT=str(CARLA_ROOT), CARLA_SERVER=str(CARLA_ROOT/'CarlaUE4.sh'),
               LEADERBOARD_ROOT=str(REPO_ROOT/'Bench2Drive/leaderboard'),
               SCENARIO_RUNNER_ROOT=str(REPO_ROOT/'Bench2Drive/scenario_runner'),
               WORK_DIR=str(REPO_ROOT), SAVE_PATH=str(save_path), ROUTES=job['xml'],
               CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=str(gpu),
               PYTHONUNBUFFERED='1', DATAGEN='0',
               MINEVLA_MINING_ENVIRONMENT='1', MINEVLA_TRAFFIC_SEED=str(job['seed']))
    # Use the same current Python/conda env. Never force the old py3.7 egg into py3.8/3.10.
    py_api = CARLA_ROOT/'PythonAPI/carla'
    tag = 'py{}.{}'.format(sys.version_info.major, sys.version_info.minor)
    eggs = sorted((py_api/'dist').glob('carla-*{}-linux-x86_64.egg'.format(tag)))
    # Both repository root and Bench2Drive/leaderboard contain a regular
    # Python package named team_code. Root must precede Bench2Drive or
    # imports of team_code.agent_simlingo resolve to the wrong package.
    # The root leaderboard and scenario_runner directories are containers,
    # not the actual Python packages; retain the explicit Bench2Drive paths.
    paths = [str(REPO_ROOT), str(REPO_ROOT/'Bench2Drive/leaderboard'),
             str(REPO_ROOT/'Bench2Drive/scenario_runner'),
             str(REPO_ROOT/'team_code'), str(py_api)]
    if eggs:
        paths.append(str(eggs[0]))
    if env.get('PYTHONPATH'):
        paths.append(env['PYTHONPATH'])
    env['PYTHONPATH'] = os.pathsep.join(paths)
    return env


def check_agent_import(job, evaluator, save_path):
    """Verify actual imports in the same environment before starting CARLA.

    Importing the evaluator as a module does not execute its main() and
    importing the Agent does not construct it or load model weights.
    """
    env = make_env(job, 0, save_path)
    code = r"""
import importlib
import importlib.util
import sys
from pathlib import Path
root = Path(sys.argv[1]).resolve()
evaluator = Path(sys.argv[2]).resolve()
agent = Path(sys.argv[3]).resolve()
# Match evaluator launch path and import order.
sys.path[0] = str(evaluator.parent)
spec = importlib.util.spec_from_file_location('_minevla_evaluator_preflight', str(evaluator))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
sys.path.insert(0, str(agent.parent))
import team_code
import leaderboard
import srunner
for package, expected in (
    (team_code, root/'team_code'),
    (leaderboard, root/'Bench2Drive/leaderboard/leaderboard'),
    (srunner, root/'Bench2Drive/scenario_runner/srunner'),
):
    actual = Path(package.__file__).resolve().parent
    if actual != expected.resolve():
        raise ImportError('{} resolved to {}; expected {}'.format(package.__name__, actual, expected))
    print('[IMPORT OK] {}: {}'.format(package.__name__, actual), flush=True)
original = importlib.import_module('team_code.agent_simlingo')
loaded = importlib.import_module(agent.stem)
if Path(loaded.__file__).resolve() != agent:
    raise ImportError('Unexpected Agent file: {}'.format(loaded.__file__))
print('[IMPORT OK] agent_simlingo: {}'.format(original.__file__), flush=True)
print('[IMPORT OK] {}: {}'.format(agent.stem, loaded.__file__), flush=True)
from team_code.minevla_environment import (MiningRouteScenario, MiningBackgroundBehavior,
                                           validate_collection_imports, EGO_BLUEPRINT,
                                           BACKGROUND_BLUEPRINTS)
validate_collection_imports()
if module.RouteScenario is not MiningRouteScenario:
    raise ImportError('Evaluator did not activate mining RouteScenario')
print('[IMPORT OK] mining environment: ego={} background={}'.format(EGO_BLUEPRINT,BACKGROUND_BLUEPRINTS), flush=True)
print('[IMPORT OK] mining camera={} lidar={} (modalities determined by selected checkpoint)'.format(loaded.CAMERA_POS,loaded.LIDAR_POS),flush=True)
"""
    print('Checking Agent and package imports before launching CARLA...', flush=True)
    try:
        completed = subprocess.run([sys.executable, '-u', '-c', code, str(REPO_ROOT),
                                    str(evaluator), str(AGENT)],
                                   cwd=str(REPO_ROOT), env=env, timeout=180)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError('Agent import preflight timed out; CARLA was not started.') from exc
    if completed.returncode != 0:
        raise RuntimeError('Agent import preflight failed (exit={}); fix the traceback above. CARLA was not started.'.format(completed.returncode))


def ports_free(ports):
    sockets = []
    try:
        for p in ports:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sockets.append(s)
            s.bind(('0.0.0.0', p))
        return True
    except OSError:
        return False
    finally:
        for s in sockets:
            s.close()


def choose_ports(slot):
    rpc = RPC_PORT_START + slot*PORT_SLOT_STRIDE
    tm = TM_PORT_START + slot*PORT_SLOT_STRIDE
    # CARLA also occupies adjacent streaming/secondary ports.
    for offset in range(0, PORT_SLOT_STRIDE-4, 4):
        if ports_free([rpc+offset+i for i in range(3)] + [tm+offset]):
            return rpc+offset, tm+offset
    raise RuntimeError('No free RPC/streaming/TM ports for slot {}'.format(slot))


def result_valid(result, rc):
    if rc != 0 or not isinstance(result, dict):
        return False, 'evaluator exit={} or missing result'.format(rc)
    cp = result.get('_checkpoint', {})
    records = cp.get('records', [])
    progress = cp.get('progress', [])
    if progress != [1, 1] or len(records) != 1:
        return False, 'incomplete route progress/record'
    status = str(records[0].get('status', '')).lower()
    if result.get('entry_status') != 'Finished' or not status or status == 'started':
        return False, 'entry_status={} route_status={}'.format(result.get('entry_status'), status)
    if any(mark in status for mark in FAILURE_MARKERS):
        return False, 'infrastructure failure: '+status
    scores = records[0].get('scores', {})
    if not all(isinstance(scores.get(k), (int,float)) for k in ('score_route','score_penalty','score_composed')):
        return False, 'missing scores'
    # 'Failed' (e.g. route blocked/deviation/timeout) is a legitimate driving result.
    return True, records[0].get('status', '')


def owned_groups(root_pid):
    # The original evaluator launches CARLA in its own process group (setsid).
    # Track only descendants of our evaluator; never pkill CARLA globally.
    try:
        rows = subprocess.check_output(['ps','-eo','pid=,ppid=,pgid='], text=True).splitlines()
        entries = [tuple(map(int,r.split())) for r in rows if len(r.split())==3]
    except (OSError, subprocess.SubprocessError, ValueError):
        return set()
    pids = {root_pid}
    while True:
        children = {p for p, pp, pg in entries if pp in pids} - pids
        if not children: break
        pids.update(children)
    return {pg for p,pp,pg in entries if p in pids and pg != os.getpgrp()}


def signal_groups(groups, sig):
    for group in groups:
        try: os.killpg(group, sig)
        except ProcessLookupError: pass
        except PermissionError: pass


def run_process(cmd, env, attempt):
    start = time.monotonic()
    timeout = JOB_TIMEOUT_HOURS*3600 if JOB_TIMEOUT_HOURS else None
    groups = set()
    with (attempt/'stdout.log').open('w', encoding='utf-8') as out, (attempt/'stderr.log').open('w', encoding='utf-8') as err:
        proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), env=env, stdout=out, stderr=err, start_new_session=True)
        groups.add(proc.pid)
        try:
            while proc.poll() is None:
                groups.update(owned_groups(proc.pid))
                if STOP.is_set() or (timeout and time.monotonic()-start > timeout):
                    # Graceful interrupt lets the evaluator run its own cleanup.
                    signal_groups({proc.pid}, signal.SIGINT)
                    try: proc.wait(timeout=15)
                    except subprocess.TimeoutExpired: pass
                    signal_groups(groups, signal.SIGTERM)
                    try: proc.wait(timeout=5)
                    except subprocess.TimeoutExpired: pass
                    signal_groups(groups, signal.SIGKILL)
                    proc.wait()
                    return -130 if STOP.is_set() else -124
                time.sleep(POLL_SECONDS)
            return proc.returncode
        finally:
            # No other evaluator shares these groups. Normally atexit has already killed CARLA.
            signal_groups(groups, signal.SIGTERM)
            if proc.poll() is None:
                try: proc.wait(timeout=5)
                except subprocess.TimeoutExpired: pass
            signal_groups(groups, signal.SIGKILL)


def job_identity(job, cfg):
    stat = CHECKPOINT.stat()
    from omegaconf import OmegaConf
    training_cfg = OmegaConf.load(str(cfg))
    metadata_checkpoint = Path(str(training_cfg.model.scene_encoder_checkpoint)).expanduser().resolve()
    return dict(ego_state_metadata_checkpoint=str(metadata_checkpoint),
                ego_state_metadata_checkpoint_sha256=file_digest(metadata_checkpoint),xml=job['xml'],xml_sha256=job['xml_sha256'],route_id=job['route_id'],seed=job['seed'],
                experiment=EXPERIMENT,mine_bev_enabled=EXPECTED_BEV,scene_encoder_enabled=EXPECTED_SCENE,model_sha256=file_digest(REPO_ROOT/'simlingo_training/models/minevla.py'),
                dataset_sha256=file_digest(REPO_ROOT/'simlingo_training/dataloader/dataset_mine.py'),
                checkpoint=str(CHECKPOINT.resolve()),checkpoint_size=stat.st_size,checkpoint_mtime_ns=stat.st_mtime_ns,
                config_sha256=file_digest(cfg),agent_sha256=file_digest(AGENT),
                inference_sha256=file_digest(REPO_ROOT/'team_code/minevla_inference.py'),
                evaluator_sha256=file_digest(REPO_ROOT/'Bench2Drive/leaderboard/leaderboard/leaderboard_evaluator.py'),
                mining_environment_sha256=file_digest(REPO_ROOT/'team_code/minevla_environment.py'),
                collection_revision=COLLECTION_REVISION,
                collection_source_sha256={rel:file_digest(REPO_ROOT/rel) for rel in COLLECTION_SOURCES},
                active_data_provider_sha256=file_digest(REPO_ROOT/'Bench2Drive/scenario_runner/srunner/scenariomanager/carla_data_provider.py'),
                active_criteria_sha256=file_digest(REPO_ROOT/'Bench2Drive/scenario_runner/srunner/scenariomanager/scenarioatomics/atomic_criteria.py'),
                agent_wrapper_sha256=file_digest(REPO_ROOT/'Bench2Drive/leaderboard/leaderboard/autoagents/agent_wrapper.py'),
                controller_config_sha256=file_digest(REPO_ROOT/'team_code/config_simlingo.py'))


def run_job(job, slot, evaluator, cfg, root):
    base = root / ('seed_{}'.format(job['seed'])) / job['key']
    base.mkdir(parents=True, exist_ok=True)
    identity = job_identity(job, cfg)
    result_path = base/'results.json'
    complete = read_json(base/'completed.json')
    if SKIP_COMPLETED and isinstance(complete,dict) and complete.get('identity') == identity:
        ok, status = result_valid(read_json(result_path), 0)
        if ok:
            print('[SKIP] {} seed={} {}'.format(job['key'],job['seed'],status),flush=True)
            return dict(job, outcome='completed', status=status, result=str(result_path), skipped=True)
    # Do not let a stale success appear to be from a new experiment.
    for p in (result_path, base/'completed.json'):
        if p.exists():
            archive = base/('previous_{}_{}'.format(time.time_ns(),p.name))
            p.rename(archive)
    reason = 'not started'
    for i in range(MAX_ATTEMPTS):
        if STOP.is_set(): break
        attempt = base/('attempt_{}_{}'.format(time.strftime('%Y%m%d_%H%M%S'),time.time_ns()))
        attempt.mkdir()
        save_path = attempt/'recordings'; save_path.mkdir()
        rpc, tm = choose_ports(slot)
        gpu, adapter = GPU_SLOTS[slot]
        command = [sys.executable,'-u',str(evaluator),'--routes',job['xml'],
                   '--routes-subset',job['route_id'],'--repetitions','1','--track','SENSORS',
                   '--checkpoint',str(attempt/'results.json'),'--debug-checkpoint',str(attempt/'live_results.txt'),
                   '--timeout',str(CLIENT_TIMEOUT_S),'--agent',str(AGENT),'--agent-config',str(CHECKPOINT),
                   '--traffic-manager-seed',str(job['seed']),'--port',str(rpc),'--traffic-manager-port',str(tm),
                   '--gpu-rank',str(adapter),'--debug','0']
        # Do not pass --resume False: B2D uses type=bool, and bool('False') is True.
        env = make_env(job, slot, save_path)
        atomic_json(attempt/'launch.json',dict(identity=identity,argv=command,cuda_gpu=gpu,graphicsadapter=adapter,
                                             requested_rpc_port=rpc,requested_tm_port=tm,save_path=str(save_path)))
        print('[RUN] {} seed={} GPU={} adapter={} attempt={}/{}\n      {}'.format(job['key'],job['seed'],gpu,adapter,i+1,MAX_ATTEMPTS,attempt),flush=True)
        rc = run_process(command,env,attempt)
        result = read_json(attempt/'results.json')
        ok, reason = result_valid(result,rc)
        atomic_json(attempt/'attempt_status.json',dict(returncode=rc,valid_result=ok,status=reason))
        if ok:
            atomic_json(result_path,result)
            atomic_json(base/'completed.json',dict(identity=identity,attempt=str(attempt),status=reason))
            print('[DONE] {} {}'.format(job['key'],reason),flush=True)
            return dict(job,outcome='completed',status=reason,result=str(result_path),skipped=False)
        print('[ERROR] {}: {} (logs: {})'.format(job['key'],reason,attempt),flush=True)
    return dict(job,outcome='interrupted' if STOP.is_set() else 'error',status=reason,result=None,skipped=False)


def write_summary(root, rows):
    atomic_json(root/'evaluation_summary.json',rows)
    records = []
    for row in rows:
        rec = {k:row.get(k) for k in ('key','xml','route_id','town','seed','outcome','status','result')}
        if row.get('result'):
            result = read_json(Path(row['result']))
            scores = result['_checkpoint']['records'][0]['scores']
            rec.update({k:scores.get(k) for k in ('score_route','score_penalty','score_composed')})
        records.append(rec)
    keys = ['key','xml','route_id','town','seed','outcome','status','result','score_route','score_penalty','score_composed']
    with (root/'evaluation_summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(records)


def main():
    evaluator,cfg = preflight()
    jobs = discover_routes()
    root = (OUTPUT_ROOT/RUN_NAME).resolve(); root.mkdir(parents=True,exist_ok=True)
    print('Python: {}\nCARLA: {}\nAgent: {}\nCheckpoint: {}\nRoutes x seeds: {}\nGPU slots: {}\nOutputs: {}'.format(sys.executable,CARLA_ROOT,AGENT,CHECKPOINT,len(jobs),GPU_SLOTS,root),flush=True)
    # SAVE_PATH must be set for the evaluator's local sensor configuration.
    # This directory is for imports only; no driving samples are produced here.
    check_agent_import(jobs[0], evaluator, root)
    print('Evaluator starts its own CARLA. Do not launch another CARLA using the same GPU/ports.',flush=True)
    pending=deque(jobs); free=deque(range(len(GPU_SLOTS))); active={}; rows=[]
    with ThreadPoolExecutor(max_workers=len(GPU_SLOTS)) as pool:
        try:
            while pending or active:
                while pending and free and not STOP.is_set():
                    slot=free.popleft(); job=pending.popleft()
                    active[pool.submit(run_job,job,slot,evaluator,cfg,root)]=(slot,job)
                if not active: break
                done,_=wait(active,timeout=1,return_when=FIRST_COMPLETED)
                for f in done:
                    slot,job=active.pop(f); free.append(slot)
                    try: rows.append(f.result())
                    except Exception as e:
                        print('[ERROR] {}: {}'.format(job['key'],e),flush=True)
                        rows.append(dict(job,outcome='error',status=str(e),result=None,skipped=False))
                    write_summary(root,rows)
        except KeyboardInterrupt:
            print('\nInterrupted; stopping owned evaluator processes...',flush=True); STOP.set()
            for f,(slot,job) in active.items():
                try: rows.append(f.result())
                except Exception as e: rows.append(dict(job,outcome='error',status=str(e),result=None))
        finally:
            for job in pending: rows.append(dict(job,outcome='not_run',status='interrupted',result=None))
            write_summary(root,rows)
    print('Finished: {}/{} valid evaluation results. {}'.format(sum(r['outcome']=='completed' for r in rows),len(jobs),root),flush=True)
    return 0 if len(rows)==len(jobs) and all(r['outcome']=='completed' for r in rows) else 1


if __name__ == '__main__':
    sys.exit(main())
