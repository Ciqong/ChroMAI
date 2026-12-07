PHRASE_WRITER = 'levare_phrase_writer'
PHRASE_SELECTOR = 'levare_phrase_selector'
PHRASE_SCOPES = (PHRASE_WRITER, PHRASE_SELECTOR)


def dataset_type(family):
    if family == 'levare_v1':
        from .data import LevareDataset
        return LevareDataset
    if family == 'chart_composer_v2':
        from maichart.composer_v2.stream_data import StreamDataset
        return StreamDataset
    raise ValueError(f'Unknown continuous composer family: {family}')
