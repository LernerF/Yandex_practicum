"""Запуски практики 2: обучение -> инференс (10 эпизодов) -> results.csv.

    python run_experiments.py                    # все эксперименты
    python run_experiments.py --only baseline    # один эксперимент
    python run_experiments.py --device cpu --extra --num_envs 8 --max_iters 5   # проверка без GPU

train.py не меняется: для каждого опыта создаётся копия logs/<имя>/train_used.py. В неё
добавлены защита от NaN (одинаковая везде) и, для опытов с наградой, одна строка перед
registry.load(...). Готовые запуски пропускаются, упавший запуск не останавливает остальные.
"""

import argparse
import csv
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ANCHOR = "    raw_env = registry.load(ENV_NAME, config=env_cfg)\n"

# Изредка физика в одной из тысяч сред расходится. Среда помечает её done и сбрасывает,
# но отдаёт reward = NaN, и rsl-rl останавливает обучение. Награда такого шага заменяется на 0.
# Защита одинакова во всех опытах; NaN без сброса среды по-прежнему останавливает запуск.
GUARD_ANCHOR = "    brax_env.cfg = {}\n"
GUARD = '''
    env_step = brax_env.step

    def step_without_nan(action):
        obs, reward, done, info = env_step(action)
        bad = torch.isnan(reward) & (done > 0)
        if bad.any():
            print(f"NaN-защита: сброшено сред: {int(bad.sum())}")
            reward = torch.where(bad, torch.zeros_like(reward), reward)
        return obs, reward, done, info

    brax_env.step = step_without_nan
'''

# имя: (строка в train.py, флаги train.py). У каждого опыта одно отличие от baseline.
EXPERIMENTS = {
    "baseline": ("", []),
    "max_iters_500": ("", ["--max_iters", "500"]),
    "box_target_strong": ("env_cfg.reward_config.scales.box_target = 40.0", []),
    "qpos_strong": ("env_cfg.reward_config.scales.robot_target_qpos = 30.0", []),
    "no_floor_collision_x10": ("env_cfg.reward_config.scales.no_floor_collision = 2.5", []),
    # Повтор той же команды: первый baseline дал SR 0/10, проверяем разброс между запусками.
    "baseline_repeat": ("", []),
}
FIELDS = ["experiment", "code_change", "command", "mean_reward", "sr", "grasps",
          "inference_reward", "train_minutes", "checkpoint"]


def run_logged(cmd, log_path):
    """Запускает команду, дублируя вывод на экран и в файл."""
    env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONUNBUFFERED": "1"}
    with open(log_path, "w", encoding="utf-8") as log:
        proc = subprocess.Popen(cmd, cwd=Path.cwd(), env=env, text=True, encoding="utf-8",
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        for line in proc.stdout:
            log.write(line)
            print(line, end="", flush=True)
    if proc.wait() != 0:
        raise SystemExit(f"Команда завершилась с ошибкой, смотрите {log_path}")


def last_checkpoint(log_dir):
    return max(log_dir.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))


def parse(name, log_dir):
    """Собирает строку таблицы только из логов; отсутствие числа считается ошибкой."""
    train = (log_dir / "train.log").read_text(encoding="utf-8")
    infer = (log_dir / "inference.log").read_text(encoding="utf-8")
    rewards = re.findall(r"Mean reward:\s*(-?[\d.]+)", train)
    minutes = re.search(r"Обучение завершено за \d+ с \(([\d.]+) мин\)", train)
    total = re.search(r"захватов (\d+/\d+), success rate = (\d+/\d+), средняя награда (-?[\d.]+)", infer)
    if not (rewards and minutes and total):
        raise SystemExit(f"{name}: в логах не хватает итоговых чисел")
    line, flags = EXPERIMENTS[name]
    return {
        "experiment": name, "code_change": line or "—",
        "command": " ".join(["python3 train.py", *flags, "--exp_name", name]),
        "mean_reward": rewards[-1], "sr": total[2], "grasps": total[1],
        "inference_reward": total[3], "train_minutes": minutes[1],
        "checkpoint": last_checkpoint(log_dir).name,
    }


def run(name, extra, episodes, device):
    log_dir = Path("logs") / name
    done = log_dir / "DONE"
    if done.exists():
        print(f"[{name}] уже готов, пропускаю")
        return
    if log_dir.exists():  # прерванный запуск не удаляем и не смешиваем с новым
        log_dir.rename(log_dir.with_name(f"_interrupted_{name}_{int(time.time())}"))
    log_dir.mkdir(parents=True)

    line, flags = EXPERIMENTS[name]
    source = (ROOT / "train.py").read_text(encoding="utf-8")
    if source.count(ANCHOR) != 1 or source.count(GUARD_ANCHOR) != 1:
        raise SystemExit("В train.py не найдено место для вставки строки")
    source = source.replace(GUARD_ANCHOR, GUARD_ANCHOR + GUARD)
    if line:
        source = source.replace(ANCHOR, f"    {line}\n{ANCHOR}")
    # Печать весов ничего не меняет в обучении, но подтверждает их в train.log.
    source = source.replace(ANCHOR, '    print(f"reward_config.scales:{env_cfg.reward_config.scales}")\n' + ANCHOR)
    script = log_dir / "train_used.py"
    script.write_text(source, encoding="utf-8")

    dev = ["--device", device] if device else []
    print(f"\n######## {name} ########", flush=True)
    run_logged([sys.executable, str(script), *flags, *extra, *dev, "--exp_name", name], log_dir / "train.log")
    run_logged([sys.executable, str(ROOT / "inference.py"), "--checkpoint", str(last_checkpoint(log_dir)),
                "--episodes", str(episodes), "--record", str(log_dir / "video.mp4"), *dev],
               log_dir / "inference.log")
    parse(name, log_dir)
    done.touch()


def collect():
    rows = [parse(n, Path("logs") / n) for n in EXPERIMENTS if (Path("logs") / n / "DONE").exists()]
    with open("results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(f"{r['experiment']:<24} mean_reward={r['mean_reward']:<10} SR={r['sr']:<6} {r['train_minutes']} мин")


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    fig, ax = plt.subplots(figsize=(9, 5))
    for name in EXPERIMENTS:
        log_dir = Path("logs") / name
        if not (log_dir / "DONE").exists():
            continue
        events = EventAccumulator(str(log_dir), size_guidance={"scalars": 0})
        events.Reload()
        points = events.Scalars("Train/mean_reward")
        ax.plot([p.step for p in points], [p.value for p in points], label=name)
    ax.set(xlabel="Итерация", ylabel="mean_reward",
           title="Кривые обучения (у опытов с наградой своя шкала mean_reward)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig("learning_curves.png", dpi=150)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=EXPERIMENTS)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--device", help="cuda:0 или cpu; по умолчанию выбирает код курса")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
                    help="флаги train.py только для проверки установки")
    a = ap.parse_args()
    failed = []
    for exp in [a.only] if a.only else EXPERIMENTS:
        try:
            run(exp, a.extra, a.episodes, a.device)
        except SystemExit as error:
            print(f"[{exp}] {error}", flush=True)
            failed.append(exp)
        collect()
        plot()
    if failed:
        raise SystemExit(f"Не завершены: {', '.join(failed)}")
