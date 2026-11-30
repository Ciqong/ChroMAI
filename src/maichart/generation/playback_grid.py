"""Exact timing cells within MiaView's signed 32-bit division range."""
from fractions import Fraction
from math import isqrt
import re


MAX_DIVISION = 2**31 - 1
_GRID = re.compile(r'\{([0-9]+)\}')
_LONG_GRID = re.compile(r'\{[0-9]{10,}\}')


class PlaybackGridError(ValueError):
    """The exact gap cannot be emitted within the player's integer/cell limits."""


def _prime_powers(value):
    factors = []
    prime = 2
    while prime <= min(isqrt(value), 65536):
        power = 1
        while value % prime == 0:
            value //= prime
            power *= prime
        if power > 1:
            factors.append(power)
        prime = 3 if prime == 2 else prime + 2
    if value > 1:
        factors.append(value)
    return factors


def bounded_cells(bars):
    """Express a gap as positive unit fractions, without shifting either end."""
    a, b = bars.as_integer_ratio()
    factors = _prime_powers(b) or [1]
    limit = MAX_DIVISION // max(factors)
    if limit:
        scale = 1 << (limit.bit_length() - 1)
        # Since the factors are coprime, these residues give an exact
        # decomposition k/scale + sum(c / (scale * prime_power)).
        pieces = []
        remainder = a * scale
        for m in factors:
            c = a * scale * pow(b // m, -1, m) % m
            pieces.append((c, scale * m))
            remainder -= c * (b // m)
        whole, residue = divmod(remainder, b)
        pieces.append((whole, scale))
        if not residue and whole >= 0 and sum(c // scale for c, _ in pieces) <= 4096:
            for count, division in pieces:
                # A binary expansion avoids writing thousands of empty commas.
                large, small = divmod(count, scale)
                for _ in range(large):
                    yield division // scale
                while small:
                    bit = small & -small
                    yield division // bit
                    small -= bit
            return
    raise PlaybackGridError(f'MiaView 无法用当前支持的分拍无损表示这段间隔（{bars * 4} 拍）。')


def _large_grid(text):
    return any(int(m[0][1:-1]) > MAX_DIVISION for m in _LONG_GRID.finditer(text))


def compatible_inote(text):
    if not _large_grid(text):
        return text
    cells = text.split(',')
    result = []
    division = output_division = 4
    i = 0
    while i < len(cells) - 1:
        start = i
        inherited = division
        first_grid = _GRID.search(cells[i])
        gap = Fraction()
        oversized = False
        while i < len(cells) - 1:
            cell = cells[i]
            if i > start and _GRID.sub('', cell).strip():
                break  # preserve every note and every tempo or other directive
            for match in _GRID.finditer(cell):
                division = int(match[1])
            oversized |= division > MAX_DIVISION
            gap += Fraction(1, division)
            i += 1
        if oversized:
            divisions = list(bounded_cells(gap))
            result.append(f'{{{divisions[0]}}}' + _GRID.sub('', cells[start]))
            result.extend(f'{{{d}}}' if d != prev else '' for prev, d in zip(divisions, divisions[1:]))
            output_division = divisions[-1]
        else:
            if first_grid is None and output_division != inherited:
                # The following run may itself change grid later. Restore the
                # inherited grid for its first cell.
                cells[start] = f'{{{inherited}}}' + cells[start]
            result.extend(cells[start:i])
            output_division = division
    result.append(cells[-1])
    return ','.join(result)


def compatible_document(text):
    """Adapt old generated files for playback while retaining metadata and other slots."""
    if not _large_grid(text):
        return text
    from maichart.event_timing import parse_event_chart_text
    slots = []
    def convert(match):
        content = compatible_inote(match['content'])
        if content != match['content']:
            slots.append(int(match['slot']))
        return match['header'] + content
    adapted = re.sub(r'^(?P<header>&inote_(?P<slot>[1-6])=)(?P<content>.*?)(?=^&|\Z)',
                     convert, text, flags=re.MULTILINE | re.DOTALL)
    for slot in slots:
        if parse_event_chart_text(adapted, slot) != parse_event_chart_text(text, slot):
            raise ValueError('播放器兼容转换未通过音符与拍位核对')
    return adapted
