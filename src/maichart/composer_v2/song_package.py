"""Export a validated Composer v2 chart and its matching playable audio."""
import filecmp
import os
import shutil
import subprocess
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

from maichart.generation.event_compile import write_playable_chart

TRACK_SUFFIXES = {'.mp3', '.wav', '.ogg'}


def package_paths(audio, output, *, check=False):
    output = Path(output)
    folder = output.parent
    if output.name != 'maidata.txt':
        folder /= 'song_package' if output.name.casefold() != 'song_package' else 'song_package.playable'
    suffix = Path(audio).suffix.lower()
    if suffix not in TRACK_SUFFIXES:
        if check and shutil.which('ffmpeg') is None:
            raise ValueError('导出谱面包需要 FFmpeg 转换该音频，请安装 FFmpeg 或输入 MP3、WAV、OGG。')
        suffix = '.wav'
    track = folder / ('track' + suffix)
    if check and output.exists() and output.samefile(audio):
        raise ValueError('谱面输出与输入音频不能是同一文件。')
    if check and folder.exists():
        for entry in folder.iterdir():
            if entry.stem.casefold() == 'track' and entry.suffix.lower() in TRACK_SUFFIXES and entry != track:
                raise ValueError(f'输出目录已有其他音轨 {entry.name}，请选择空目录打包。')
    return folder / 'maidata.txt', track


@contextmanager
def temporary_path(folder, suffix):
    with NamedTemporaryFile(dir=folder, suffix=suffix, delete=False) as handle:
        path = Path(handle.name)
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)


def write_generated_chart(output, points, *, package_audio=None, **metadata):
    if package_audio is None:
        return write_playable_chart(output, points, **metadata)

    output = Path(output).resolve()
    audio = Path(package_audio).resolve()
    chart, track = package_paths(audio, output, check=True)
    chart.parent.mkdir(parents=True, exist_ok=True)
    lock = chart.parent / '.chromai-package.lock'
    try:
        lock.touch(exist_ok=False)
    except FileExistsError as exc:
        raise ValueError(f'输出目录已被打包任务占用，请选择空目录：{chart.parent}') from exc
    try:
        # Recheck inside the lock when CLI invocations share a destination.
        package_paths(audio, output, check=True)
        created_track = False
        if not (track.exists() and audio.samefile(track)):
            with temporary_path(chart.parent, track.suffix) as staged_audio:
                if audio.suffix.lower() == track.suffix:
                    shutil.copyfile(audio, staged_audio)
                else:
                    subprocess.run(
                        ['ffmpeg', '-nostdin', '-v', 'error', '-y', '-i', str(audio),
                         '-map', '0:a:0', '-c:a', 'pcm_s16le', str(staged_audio)],
                        check=True, capture_output=True,
                    )
                if track.exists():
                    if not filecmp.cmp(track, staged_audio, shallow=False):
                        raise ValueError(f'输出目录已有不同内容的 {track.name}，请选择空目录打包。')
                else:
                    os.replace(staged_audio, track)
                    created_track = True
        try:
            result = write_playable_chart(output, points, **metadata)
            if chart != output:
                with temporary_path(chart.parent, '.tmp') as staged_chart:
                    shutil.copyfile(result, staged_chart)
                    os.replace(staged_chart, chart)
            return result
        except BaseException:
            if created_track:
                track.unlink(missing_ok=True)
            raise
    finally:
        lock.unlink()
