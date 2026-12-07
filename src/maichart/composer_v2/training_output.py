"""Shared preflight for the WebUI and the training worker."""
from pathlib import Path
import re


WEIGHTS = ('composer_v2_last.pt', 'composer_v2_best.pt', 'composer_v2_inference.pt')


def weight_names(family):
    if family not in ('chart_composer_v2', 'levare_v1'):
        raise ValueError('Unknown training family')
    return WEIGHTS if family == 'chart_composer_v2' else tuple(name.replace('composer_v2','levare_v1') for name in WEIGHTS)


def check_destination(directory, mode, parent, family='chart_composer_v2'):
    directory = Path(directory).resolve()
    own = weight_names(family)
    other = weight_names('levare_v1' if family == 'chart_composer_v2' else 'chart_composer_v2')
    if any((directory / n).exists() for n in other) or any(directory.glob(other[0].replace('last', 'epoch_*'))):
        raise ValueError('目标目录已有另一模型族的权重，请选择新目录')
    same_directory = parent is not None and Path(parent).resolve().parent == directory
    if mode == 'resume' and same_directory:
        name = Path(parent).name
        if name in own[:2] or re.fullmatch(re.escape(own[0][:-7]) + r'epoch_\d+\.pt', name):
            return
    if mode == 'finetune' and same_directory:
        raise ValueError('finetune 必须使用新的 checkpoint 目录')
    if any((directory / name).exists() for name in own) or any(directory.glob(own[0].replace('last','epoch_*'))):
        raise ValueError(f'{mode} 输出目录已有 Composer v2 权重。请从原目录续训，或选择新的输出目录：{directory}')


def check_resume_work(checked, epochs, max_steps):
    saved = checked.get('training_contract', {}).get('epochs')
    if saved is not None and epochs != saved:
        raise ValueError(f'严格续训沿用检查点的总目标 {saved} 轮。')
    if checked.get('epoch', 0) >= epochs:
        raise ValueError(f'已完成总目标 {epochs} 轮。请使用微调开启下一轮训练。')
    attempts = checked.get('update_attempts', checked.get('optimizer_steps', 0))
    if max_steps and attempts >= max_steps:
        raise ValueError(f'检查点已累计尝试 {attempts} 次，请提高更新上限或填 0 取消上限。')
