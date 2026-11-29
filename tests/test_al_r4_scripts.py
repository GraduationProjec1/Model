"""Đợt GPU 1 (docs/design/2026-11-12-dot-gpu-1): scripts/run_al.sh và case al_r4 của scripts/vast_train_and_sync.sh
chạy hết B0 -> B4 -> B1 trong một lệnh: một run lỗi không chặn run sau, nhưng lỗi phải hiện ở mã thoát; chạy lại đúng
lệnh cũ thì bỏ qua phần đã xong (kể cả test2019 đã chấm).

Script được chép sang một repo tạm (REPO = thư mục cha của scripts/), python và rclone/git là bản giả, nên test không
ghi vào data/ thật và không chạm Drive.
"""

import shutil
import subprocess
from pathlib import Path

import pytest
from conftest import REPO_ROOT

R3_REAL, R3_ALL = 'al_margin_k_B500_r3_real', 'al_margin_k_B500_r3_all'
S1, R4 = 'al_margin_k_B500_r3_real_s1', 'al_margin_k_B500_r4'
R4_PQ = 'al_margin_k_B500_r4_pq'

FAKE_PYTHON = r"""#!/bin/bash
echo "$*" >> "$CALLS"
[[ $1 == -c && -n ${FAIL_PY_C:-} ]] && exit 1
[[ $1 == -m ]] || exit 0
module=$2; shift 2
stage=""; variant=""; name=""; test_pred=""
while [[ $# -gt 0 ]]; do
    case $1 in
        --stage) stage=$2; shift ;;
        --variant) variant=$2; shift ;;
        --name) name=$2; shift ;;
        --test-pred) test_pred=$2; shift ;;
    esac
    shift
done
camp=$REPO_UNDER_TEST/data/training/update-model/relearn-fix-v2
case $module in
    autocheckout.update_model)
        if [[ $stage == final_test ]]; then
            [[ " ${FAIL_TEST:-} " == *" $variant "* ]] && { echo "Traceback: final_test $variant"; exit 1; }
        elif [[ $stage == al ]]; then
            [[ " ${FAIL_AL:-} " == *" $variant "* ]] && { echo "Traceback: al $variant"; exit 1; }
            mkdir -p "$camp/stages" "$camp/runs/EXP-FB-FT-$variant/task_5"
            touch "$camp/stages/$variant.json" "$camp/runs/EXP-FB-FT-$variant/task_5/pred_val.npz"
        fi ;;
    tools.p1_check)
        [[ -n ${FAIL_P1:-} ]] && { echo "P1 lệch"; exit 2; } ;;
    tools.al_score)
        mkdir -p "$AC_DATA/relearn/active/scored" "$AC_DATA/relearn/active/scored_test"
        touch "$AC_DATA/relearn/active/scored/$name.json"
        if [[ -n $test_pred ]]; then
            [[ -f $AC_DATA/relearn/active/scored_test/$name.json ]] && { echo "FileExistsError"; exit 1; }
            touch "$AC_DATA/relearn/active/scored_test/$name.json"
        fi ;;
esac
exit 0
"""


def _repo(tmp_path: Path, *scripts: str) -> Path:
    repo = tmp_path / 'repo'
    (repo / 'scripts').mkdir(parents=True)
    for script in scripts:
        shutil.copy(REPO_ROOT / 'scripts' / script, repo / 'scripts' / script)
    data = tmp_path / 'data'
    for v in (R3_REAL, R3_ALL, S1, R4):
        (data / 'relearn/variants' / v).mkdir(parents=True)
        (data / 'relearn/variants' / v / 'train_task_5_fix.json').write_text('{}')
    return repo


def _env(tmp_path: Path, repo: Path, **extra: str) -> dict:
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir(exist_ok=True)
    (bin_dir / 'python').write_text(FAKE_PYTHON)
    (bin_dir / 'git').write_text('#!/bin/bash\nexit 0\n')
    for tool in ('python', 'git'):
        (bin_dir / tool).chmod(0o755)
    path = f'{bin_dir}:/usr/bin:/bin:/usr/sbin:/sbin'
    return {'PATH': path, 'HOME': str(tmp_path), 'CALLS': str(tmp_path / 'calls.txt'),
            'AC_DATA': str(tmp_path / 'data'), 'REPO_UNDER_TEST': str(repo), **extra}


def _run_al(tmp_path: Path, *args: str, **extra: str) -> subprocess.CompletedProcess:
    repo = tmp_path / 'repo' if (tmp_path / 'repo').exists() else _repo(tmp_path, 'run_al.sh')
    return subprocess.run(['bash', str(repo / 'scripts/run_al.sh'), *args], env=_env(tmp_path, repo, **extra),
                          capture_output=True, text=True)


def _calls(tmp_path: Path, module: str) -> list[str]:
    path = tmp_path / 'calls.txt'
    lines = path.read_text().splitlines() if path.exists() else []
    return [line for line in lines if f'-m {module}' in line]


def test_b0_rerun_skips_the_test2019_score_already_written(tmp_path):
    """B0 bị ngắt sau khi chấm r3_real: chạy lại đúng lệnh thì r3_real bỏ qua al_score, r3_all vẫn được chấm."""
    scored_test = tmp_path / 'data/relearn/active/scored_test'
    _repo(tmp_path, 'run_al.sh')
    scored_test.mkdir(parents=True)
    (scored_test / f'{R3_REAL}.json').write_text('{}')
    result = _run_al(tmp_path, 'test', R3_REAL, R3_ALL, '--confirm-test')
    assert result.returncode == 0, result.stdout + result.stderr
    scores = _calls(tmp_path, 'tools.al_score')
    assert [R3_ALL in c for c in scores] == [True]
    assert (scored_test / f'{R3_ALL}.json').is_file()


def test_b0_failure_of_one_model_still_scores_the_other_and_exits_nonzero(tmp_path):
    result = _run_al(tmp_path, 'test', R3_REAL, R3_ALL, '--confirm-test', FAIL_TEST=R3_REAL)
    assert result.returncode != 0
    assert (tmp_path / f'data/relearn/active/scored_test/{R3_ALL}.json').is_file()
    assert not (tmp_path / f'data/relearn/active/scored_test/{R3_REAL}.json').exists()
    assert f'[LỖI] {R3_REAL}' in result.stdout + result.stderr


def test_a_failed_training_does_not_stop_the_next_run_but_fails_the_command(tmp_path):
    result = _run_al(tmp_path, S1, R4, FAIL_AL=S1)
    assert result.returncode != 0
    trained = [c for c in _calls(tmp_path, 'autocheckout.update_model') if '--stage al' in c]
    assert len(trained) == 2 and R4 in trained[1]
    scores = _calls(tmp_path, 'tools.al_score')
    assert len(scores) == 1 and R4 in scores[0]
    assert f'[LỖI] {S1}' in result.stdout + result.stderr


def test_training_runs_score_and_exit_zero(tmp_path):
    result = _run_al(tmp_path, S1, R4)
    assert result.returncode == 0, result.stdout + result.stderr
    assert len(_calls(tmp_path, 'tools.al_score')) == 2 and len(_calls(tmp_path, 'tools.al_report')) == 1


def test_a_stale_prediction_without_a_stage_is_not_scored(tmp_path):
    """pred_val.npz của lần chạy dở trước, stage chưa có: không chấm (điểm của run chưa xong)."""
    repo = _repo(tmp_path, 'run_al.sh')
    run = repo / f'data/training/update-model/relearn-fix-v2/runs/EXP-FB-FT-{S1}/task_5'
    run.mkdir(parents=True)
    (run / 'pred_val.npz').write_text('')
    result = _run_al(tmp_path, S1, FAIL_AL=S1)
    assert result.returncode != 0 and _calls(tmp_path, 'tools.al_score') == []



def test_round4_pq_reuses_the_round4_data_and_trains_under_its_own_name(tmp_path):
    """E1 của plan A: không dựng dữ liệu mới khi đã có variant _r4; train, chấm với tên _r4_pq."""
    result = _run_al(tmp_path, R4_PQ)
    assert result.returncode == 0, result.stdout + result.stderr
    assert _calls(tmp_path, 'tools.al_round2') == [] and _calls(tmp_path, 'tools.al_build_variant') == []
    trained = [c for c in _calls(tmp_path, 'autocheckout.update_model') if '--stage al' in c]
    assert len(trained) == 1 and f'--variant {R4_PQ}' in trained[0]
    scores = _calls(tmp_path, 'tools.al_score')
    assert len(scores) == 1 and f'--name {R4_PQ}' in scores[0]


def test_round4_pq_builds_the_round4_data_when_missing(tmp_path):
    repo = _repo(tmp_path, 'run_al.sh')
    shutil.rmtree(tmp_path / 'data/relearn/variants' / R4)
    result = _run_al(tmp_path, R4_PQ)
    assert result.returncode == 0, result.stdout + result.stderr
    [build] = _calls(tmp_path, 'tools.al_round2')
    assert '--from al_margin_k_B500_r3_real' in build
    assert repo.exists()


FAKE_RUN_AL = r"""#!/bin/bash
echo "run_al $* REUSE_FEATURES=${REUSE_FEATURES:-unset}" >> "$CALLS"
for pattern in ${FAIL_STEP:-}; do [[ " $* " == *" $pattern "* ]] && exit 1; done
exit 0
"""


def _vast(tmp_path: Path, task: str = 'al_r4', skip: tuple = (), files: tuple = (),
          **extra: str) -> tuple[subprocess.CompletedProcess, Path]:
    repo = _repo(tmp_path, 'vast_train_and_sync.sh')
    (repo / 'scripts/run_al.sh').write_text(FAKE_RUN_AL)
    camp = repo / 'data/training/update-model/relearn-fix-v2'
    data = tmp_path / 'data'
    need = [camp / 'plan.json', camp / 'stages/baseline.json',
            data / 'relearn/active/selections/margin_k_B500_r2.json',
            data / 'relearn/active/selections/margin_k_B500_r3.json',
            data / 'relearn/active/splits/val_a_split.json', data / 'relearn/variants/e1/train_task_5_fix.json',
            data / f'relearn/variants/{R3_REAL}/train_rows.json']
    for v in ('al_margin_k_B500_r2', R3_REAL, R3_ALL):
        need += [camp / f'stages/{v}.json', camp / f'runs/EXP-FB-FT-{v}/task_5/task_final.pth',
                 camp / f'runs/EXP-FB-FT-{v}/task_5/pred_val.npz', camp / f'scored/{v}/calibration_count_m2.json',
                 camp / f'scored/{v}/calibration_count_groups.json']
    need += [data / 'eval/val_full.json', data / 'rpc/val2019/x.jpg']
    need += [repo / f for f in files]
    for f in need:
        if f.name in skip:
            continue
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text('{}')
    env = _env(tmp_path, repo, SKIP_MD5='1', AUTO_DESTROY='0', SYNC_EVERY_MIN='0', **extra)
    result = subprocess.run(['bash', str(repo / 'scripts/vast_train_and_sync.sh'), task], env=env,
                            capture_output=True, text=True)
    metadata = next((repo / 'data/training/update-model').glob(f'vast_logs_{task}_*/run_metadata.txt'))
    return result, metadata


def test_al_r4_records_exit_0_when_every_step_passes(tmp_path):
    result, metadata = _vast(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'Exit Code: 0' in metadata.read_text()


def test_al_r4_runs_every_step_after_a_failed_b0_and_records_the_failure(tmp_path):
    result, metadata = _vast(tmp_path, FAIL_STEP='test', R4_FREEZE='1')
    steps = [line for line in (tmp_path / 'calls.txt').read_text().splitlines() if line.startswith('run_al')]
    assert len(steps) == 3 and S1 in steps[1] and 'al_margin_k_B500_r3_freeze' in steps[2]
    assert result.returncode != 0
    text = metadata.read_text()
    assert 'Exit Code: 0' not in text and '[LỖI]' in text and 'B0' in text


def _steps(tmp_path: Path) -> list[str]:
    return [line for line in (tmp_path / 'calls.txt').read_text().splitlines() if line.startswith('run_al')]


def test_attn_e1_checks_p1_then_trains_r4_pq_with_reuse_and_breaks_down_the_errors(tmp_path):
    result, metadata = _vast(tmp_path, 'attn_e1')
    assert result.returncode == 0, result.stdout + result.stderr
    [check] = _calls(tmp_path, 'tools.p1_check')
    assert f'EXP-FB-FT-{R3_REAL}/task_5/task_final.pth' in check and '--device cuda' in check
    assert '--img-root ' + str(tmp_path / 'data/rpc') in check
    assert _steps(tmp_path) == [f'run_al {R4_PQ} REUSE_FEATURES=1']
    [breakdown] = _calls(tmp_path, 'tools.error_breakdown')
    assert f'EXP-FB-FT-{R4_PQ}/task_5/pred_val.npz' in breakdown and f'scored/{R4_PQ}.json' in breakdown
    assert 'Exit Code: 0' in metadata.read_text()


def test_attn_e1_trains_without_reuse_when_p1_changes_the_outputs(tmp_path):
    result, metadata = _vast(tmp_path, 'attn_e1', FAIL_P1='1')
    assert _steps(tmp_path) == [f'run_al {R4_PQ} REUSE_FEATURES=0']
    assert result.returncode != 0
    text = metadata.read_text()
    assert '[LỖI]' in text and 'G0' in text


def test_attn_e1_stops_before_any_gpu_work_when_an_input_is_missing(tmp_path):
    result, _ = _vast(tmp_path, 'attn_e1', skip=('val_full.json',))
    assert result.returncode == 3
    calls = tmp_path / 'calls.txt'
    text = calls.read_text() if calls.exists() else ''
    assert 'tools.p1_check' not in text and 'run_al' not in text


@pytest.mark.parametrize('task, variant', [('attn_e2', 'al_margin_k_B500_r4_pqx'), ('attn_e3', 'al_margin_k_B500_r4_x'),
                                           ('attn_e4', 'al_margin_k_B500_r4_pqc'), ('attn_e5', 'al_margin_k_B500_r4_pqxc')])
def test_attn_b_runs_train_their_own_variant(tmp_path, task, variant):
    result, metadata = _vast(tmp_path, task)
    assert result.returncode == 0, result.stdout + result.stderr
    assert _steps(tmp_path) == [f'run_al {variant} REUSE_FEATURES=1']
    [breakdown] = _calls(tmp_path, 'tools.error_breakdown')
    assert f'EXP-FB-FT-{variant}/task_5/pred_val.npz' in breakdown


R4_PQM = 'al_margin_k_B500_r4_pqm'
R4_RUN = f'data/training/update-model/relearn-fix-v2/runs/EXP-FB-FT-{R4}/task_5'
M6_FILES = (f'{R4_RUN}/task_final.pth', f'{R4_RUN}/run_info.json', '../data/eval/val_task_5.json')


def test_attn_m1_checks_p1_then_trains_r4_pqm(tmp_path):
    """M1 (plan M1/M6 §3.5): A + prototype margin loss, same steps as E1."""
    result, metadata = _vast(tmp_path, 'attn_m1')
    assert result.returncode == 0, result.stdout + result.stderr
    assert len(_calls(tmp_path, 'tools.p1_check')) == 1
    assert _steps(tmp_path) == [f'run_al {R4_PQM} REUSE_FEATURES=1']
    [breakdown] = _calls(tmp_path, 'tools.error_breakdown')
    assert f'EXP-FB-FT-{R4_PQM}/task_5/pred_val.npz' in breakdown


def test_m6_res_predicts_r4_at_each_resolution_and_scores_it(tmp_path):
    """M6 (plan M1/M6 §2.2): r4 predicted at 640, 800, 960 without training, each scored by al_score."""
    result, metadata = _vast(tmp_path, 'm6_res', files=M6_FILES)
    assert result.returncode == 0, result.stdout + result.stderr
    predicts = _calls(tmp_path, 'tools.predict_resolution')
    assert [p.split('--resolution ')[1].split()[0] for p in predicts] == ['640', '800', '960']
    for line in predicts:
        assert f'{R4_RUN}/task_final.pth' in line and f'{R4_RUN}/run_info.json' in line
        assert '--ann-dir ' + str(tmp_path / 'data/eval') in line and '--img-root ' + str(tmp_path / 'data/rpc') in line
    scores = _calls(tmp_path, 'tools.al_score')
    assert [s.split('--name ')[1].split()[0] for s in scores] == ['m6_r4_res640', 'm6_r4_res800', 'm6_r4_res960']
    assert 'runs/M6-r4-res800/task_5/pred_val.npz' in scores[1]
    assert not _steps(tmp_path) and not _calls(tmp_path, 'tools.p1_check')
    assert 'Exit Code: 0' in metadata.read_text()


def test_m6_res_takes_the_resolutions_from_the_environment(tmp_path):
    _vast(tmp_path, 'm6_res', files=M6_FILES, M6_RESOLUTIONS='800')
    assert ['--resolution 800' in p for p in _calls(tmp_path, 'tools.predict_resolution')] == [True]


def test_m6_res_stops_when_the_r4_run_is_missing(tmp_path):
    result, _ = _vast(tmp_path, 'm6_res', files=M6_FILES[1:])
    assert result.returncode == 3 and 'task_final.pth' in result.stdout
    assert not _calls(tmp_path, 'tools.predict_resolution')


N0_FILES = (*M6_FILES, '../data/relearn/active/scored/al_margin_k_B500_r4.json')


@pytest.mark.parametrize('task, variants', [('n3_e', ['al_margin_k_B500_r4_g2', 'al_margin_k_B500_r4_g3']),
                                            ('n2_e', ['al_margin_k_B500_r4_lkd'])])
def test_n3_and_n2_train_their_variants_then_break_down_the_errors(tmp_path, task, variants):
    """N3 (plan N1-N5 §4.4: w = 2 then 3) and N2 (§5.4: λ = 1) from r3_real like r4, same steps as E1."""
    result, metadata = _vast(tmp_path, task)
    assert result.returncode == 0, result.stdout + result.stderr
    assert len(_calls(tmp_path, 'tools.p1_check')) == 1
    assert _steps(tmp_path) == [f'run_al {v} REUSE_FEATURES=1' for v in variants]
    breakdowns = _calls(tmp_path, 'tools.error_breakdown')
    assert [f'EXP-FB-FT-{v}/task_5/pred_val.npz' in b for v, b in zip(variants, breakdowns, strict=True)] == \
        [True] * len(variants)


def test_n0_dump_predicts_r4_with_logits_checks_its_score_then_measures_n0_and_n1(tmp_path):
    result, metadata = _vast(tmp_path, 'n0_dump', files=N0_FILES)
    assert result.returncode == 0, result.stdout + result.stderr
    [predict] = _calls(tmp_path, 'tools.predict_resolution')
    assert '--resolution 0' in predict and '--dump-logits' in predict and f'{R4_RUN}/task_final.pth' in predict
    [score] = _calls(tmp_path, 'tools.al_score')
    assert '--name n0_r4_replay' in score and 'runs/N0-r4-logits/task_5/pred_val.npz' in score
    [swap] = _calls(tmp_path, 'tools.swap_rank')
    assert 'runs/N0-r4-logits/task_5/logits_val.npz' in swap and 'scored/al_margin_k_B500_r4.json' in swap
    assert len(_calls(tmp_path, 'tools.task_calib_search')) == 1
    assert not _steps(tmp_path) and 'Exit Code: 0' in metadata.read_text()


def test_n0_dump_stops_before_n0_and_n1_when_the_replay_score_differs(tmp_path):
    result, metadata = _vast(tmp_path, 'n0_dump', files=N0_FILES, FAIL_PY_C='1')
    assert result.returncode != 0
    assert not _calls(tmp_path, 'tools.swap_rank') and not _calls(tmp_path, 'tools.task_calib_search')
    assert 'N0_CHECK' in metadata.read_text()


def test_n0_dump_needs_the_r4_score(tmp_path):
    result, _ = _vast(tmp_path, 'n0_dump', files=M6_FILES)
    assert result.returncode == 3 and 'al_margin_k_B500_r4.json' in result.stdout
    assert not _calls(tmp_path, 'tools.predict_resolution')


def test_m6_roi_trains_crop_classifier_then_evaluates(tmp_path):
    logits_file = 'data/training/update-model/relearn-fix-v2/runs/N0-r4-logits/task_5/logits_val.npz'
    result, metadata = _vast(tmp_path, 'm6_roi', files=(logits_file,))
    assert result.returncode == 0, result.stdout + result.stderr
    [train_call] = _calls(tmp_path, 'tools.roi_refine_train')
    assert '--selection margin_k_B500_r3' in train_call and '--arch convnext_tiny' in train_call
    [eval_call] = _calls(tmp_path, 'tools.roi_refine_eval')
    assert 'logits_val.npz' in eval_call and '--name m6_roi_r4' in eval_call
    assert 'Exit Code: 0' in metadata.read_text()


def test_m6_roi_stops_when_logits_are_missing(tmp_path):
    result, _ = _vast(tmp_path, 'm6_roi', files=())
    assert result.returncode == 3 and 'logits_val.npz' in result.stdout
    assert not _calls(tmp_path, 'tools.roi_refine_train')


@pytest.mark.parametrize('task, variant', [
    ('r4_all_g3', 'al_margin_k_B500_r4_all_g3'),
    ('r4_res800', 'al_margin_k_B500_r4_res800'),
    ('r4_lora', 'al_margin_k_B500_r4_lora'),
    ('r4_lora_all_g3', 'al_margin_k_B500_r4_lora_all_g3'),
])
def test_new_r4_upgrade_tasks_wire_through_vast_train_and_sync(tmp_path, task, variant):
    result, metadata = _vast(tmp_path, task)
    assert result.returncode == 0, result.stdout + result.stderr
    assert len(_calls(tmp_path, 'tools.p1_check')) == 1
    assert _steps(tmp_path) == [f'run_al {variant} REUSE_FEATURES=1']
    assert any(f'--name {variant}_robust' in c and '--robust-calib' in c for c in _calls(tmp_path, 'tools.al_score'))
    assert 'Exit Code: 0' in metadata.read_text()


LORA_RUN = 'data/training/update-model/relearn-fix-v2/runs/EXP-FB-FT-al_margin_k_B500_r4_lora/task_5'
TIER1_FILES = (
    f'{LORA_RUN}/task_final.pth',
    f'{LORA_RUN}/run_info.json',
    'data/training/update-model/m6_roi/roi_classifier.pth',
    '../data/eval/val_task_5.json',
)


def test_tier1_lora_roi_dumps_logits_scores_and_runs_roi_eval(tmp_path):
    result, metadata = _vast(tmp_path, 'tier1_lora_roi', files=TIER1_FILES)
    assert result.returncode == 0, result.stdout + result.stderr
    [pred] = _calls(tmp_path, 'tools.predict_resolution')
    assert '--dump-logits' in pred and LORA_RUN in pred
    [score] = _calls(tmp_path, 'tools.al_score')
    assert '--name n0_r4_lora_replay' in score
    [roi] = _calls(tmp_path, 'tools.roi_refine_eval')
    assert '--name m6_roi_r4_lora' in roi and 'roi_classifier.pth' in roi
    assert 'Exit Code: 0' in metadata.read_text()


def test_tier1_lora_roi_stops_when_roi_checkpoint_missing(tmp_path):
    result, _ = _vast(tmp_path, 'tier1_lora_roi', files=TIER1_FILES[:2])
    assert result.returncode == 3
    assert not _calls(tmp_path, 'tools.predict_resolution')


def test_tier2_lora_all_g3_trains_dumps_trains_full_pool_roi_and_evaluates(tmp_path):
    result, metadata = _vast(tmp_path, 'tier2_lora_all_g3')
    assert result.returncode == 0, result.stdout + result.stderr
    assert _steps(tmp_path) == ['run_al al_margin_k_B500_r4_lora_all_g3 REUSE_FEATURES=1']
    [pred] = _calls(tmp_path, 'tools.predict_resolution')
    assert '--dump-logits' in pred and 'al_margin_k_B500_r4_lora_all_g3' in pred
    [train_roi] = _calls(tmp_path, 'tools.roi_refine_train')
    assert '--selection ' in train_roi and 'margin_k_B500_r3' not in train_roi
    [eval_roi] = _calls(tmp_path, 'tools.roi_refine_eval')
    assert '--name m6_roi_r4_lora_all_g3_pool' in eval_roi
    assert 'Exit Code: 0' in metadata.read_text()


def test_tier3_decoupled_cl_invokes_train_decoupled_script(tmp_path):
    repo = _repo(tmp_path, 'vast_train_and_sync.sh')
    (repo / 'scripts/train_decoupled_cl.sh').write_text('#!/bin/bash\necho "decoupled_cl_called" >> "$CALLS"\nexit 0\n')
    (repo / 'scripts/train_decoupled_cl.sh').chmod(0o755)
    env = _env(tmp_path, repo, SKIP_MD5='1', AUTO_DESTROY='0', SYNC_EVERY_MIN='0')
    result = subprocess.run(['bash', str(repo / 'scripts/vast_train_and_sync.sh'), 'tier3_decoupled_cl'],
                            env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'decoupled_cl_called' in (tmp_path / 'calls.txt').read_text()
