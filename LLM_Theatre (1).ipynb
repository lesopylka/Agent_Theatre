import json
import wave
from pathlib import Path

import nbformat
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
NS = {}
for i, cell in enumerate(nbformat.read(ROOT / 'LLM_Theatre.ipynb', 4).cells):
    if cell.cell_type == 'code' and 'definitions' in cell.metadata.get('tags', []):
        exec(compile(cell.source, f'notebook_cell_{i}', 'exec'), NS)

Theatre, validate, render = (NS[k] for k in ('Theatre', 'validate', 'render'))

class FakeModel:
    def __init__(self):
        self.count = 0
        self.failed_once = False

    def __call__(self, role, prompt, seed, limit=120, options=None):
        if options:
            return '1'
        self.count += 1
        suffix = ['Тихо.', 'Слышишь?', 'Совсем рядом.', 'Не спеши.', 'Вот так.', 'Внимательно.', 'Послушай.', 'Пожалуйста.'][self.count % 8]
        if role == 'Ты режиссер радиопьесы.':
            if 'Завязка:' in prompt:
                return 'Нина обнаруживает пустую строку в эфирной сетке.'
            if 'Конфликт:' in prompt:
                return 'Марк читает разрешение и показывает катушку Льву.'
            return 'Лев готовит шум студии, Нина прощается со слушателями.'
        if role == 'Ты автор сценических ремарок.':
            return f'На пульте мигает лампа. {suffix}'
        if not self.failed_once:
            self.failed_once = True
            return 'Нина: неверный формат'
        if 'Включи дословно' in prompt:
            return f'Вот что написано. «Песню оставьте дочке. Комнату можете передать». {suffix}'
        if 'Подтверди, что к эфиру' in prompt:
            return f'Шум студии готов к эфиру. {suffix}'
        if 'Обозначь нехватку' in prompt:
            return f'Лев, осталось 12 секунд. {suffix}'
        if 'Объясни, какие записи' in prompt:
            return f'Марк, здесь песня и шум студии. {suffix}'
        if 'Обрати внимание' in prompt:
            return f'Нужно проверить разрешение владелицы. {suffix}'
        if 'Уточни, чем' in prompt:
            return f'Лев, что слышно в комнате? {suffix}'
        if 'Опиши слышимые' in prompt:
            return f'Решетка вентилятора тихо дребезжит. {suffix}'
        if 'Коротко обратись' in prompt:
            return f'Спасибо, что слушали нашу станцию. {suffix}'
        return f'Личная запись останется дочери. {suffix}'

@pytest.mark.parametrize('bad', ['', 'Нина: тест.', 'Как ИИ не могу ответить.', 'Осталось 20 секунд.', 'Передадим песню в эфир.', 'Одна\nстрока.'])
def test_invalid(bad):
    assert validate(bad)

def test_valid_and_duplicate():
    assert validate('Лев, осталось 12 секунд.') is None
    assert validate('Лев, осталось двенадцать секунд.') is None
    assert validate('Лев, осталось 12 секунд!', ['Лев, осталось 12 секунд.']) == 'повтор'

def test_archive():
    assert 'дочке' in NS['lookup']('release', ROOT/'archive')
    with pytest.raises(ValueError):
        NS['lookup']('../README', ROOT/'archive')

@pytest.mark.parametrize('editor', [False, True])
def test_full_pipeline(editor, tmp_path):
    models = {k: FakeModel() for k in ['large', 'small']}
    theatre = Theatre(models, 'large', editor=editor, root=ROOT/'archive')
    script = theatre.run()
    assert len(theatre.plan) == 3
    assert len(script) == 12
    for act in range(1, 4):
        assert {x['speaker'] for x in script if x['act']==act} == {'Нина', 'Лев', 'Марк', 'Ремарка'}
    assert script[-1]['speaker'] == 'Нина'
    assert 'Песню оставьте дочке. Комнату можете передать' in next(x['text'] for x in script if x['act']==2 and x['speaker']=='Марк')
    assert theatre.metrics()['generated_share'] == 1
    assert theatre.metrics()['unique_lines'] == 9
    assert theatre.metrics()['rejected_drafts'] >= 1
    assert bool(theatre.metrics()['editor_calls']) == editor
    path = tmp_path/'run.json'
    theatre.save(path, 'complete')
    assert json.loads(path.read_text())['status'] == 'complete'
    def synth(name, text):
        return np.sin(np.arange(1000)/10)*0.4
    audio = tmp_path/'test.wav'
    info = render(script, synth, audio)
    assert info['final_room_seconds'] == 12
    with wave.open(str(audio)) as f:
        assert f.getnchannels() == 2
        assert f.getframerate() == 22050
        f.setpos(f.getnframes()-12*22050)
        last = np.frombuffer(f.readframes(12*22050), dtype='<i2').reshape(-1,2)
        assert len(last) == 264600
        assert np.any(last[:,0] != last[:,1])

def test_no_scripted_fallback():
    def bad(*args, **kwargs):
        return 'ошибка'
    theatre = Theatre({'large':bad,'small':bad}, 'large', root=ROOT/'archive')
    with pytest.raises(RuntimeError, match='Нет валидной генерации'):
        theatre.run()
    assert theatre.script == []
    assert len(theatre.log) == 5

def test_small_model_escalation():
    def bad(*args, **kwargs):
        return 'ошибка'
    theatre = Theatre({'large':FakeModel(),'small':bad}, 'large', root=ROOT/'archive')
    result = theatre.generate('small','actor','Звукорежиссер','Обозначь нехватку')
    assert result and theatre.log[-1]['model'] == 'large'
    assert sum(x['model']=='small' for x in theatre.log) == 5

def test_experiment_matrix(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    runs = NS['experiments']({k: FakeModel() for k in ['large','small']}, 'large', tmp_path)
    assert len(runs) == 5
    assert all(r['status']=='complete' for r in runs)
    assert len(list(tmp_path.glob('*.json'))) == 6


def test_paired_seeds():
    theatres = []
    for editor in [False, True]:
        theatre = Theatre({k: FakeModel() for k in ['large','small']}, 'large', editor=editor, root=ROOT/'archive')
        theatre.run()
        theatres.append(theatre)
    def first_actor_calls(theatre):
        result = {}
        for entry in theatre.log:
            if entry['task'] == 'actor':
                result.setdefault(entry['scope'], entry['seed'])
        return result
    assert first_actor_calls(theatres[0]) == first_actor_calls(theatres[1])


def test_address_and_final_order():
    theatre = Theatre({'large': FakeModel()}, 'large', root=ROOT/'archive')
    theatre.plan = ['Первое действие.', 'Второе действие.', 'Третье действие.']
    theatre.script = [{'kind': 'speech', 'speaker': 'Нина', 'text': 'Марк, прочитай записку.'}]
    assert theatre.next_actor(['Лев','Марк'], 0) == 'Марк'
    theatre.script[-1]['text'] = 'Нина, пора прощаться.'
    assert theatre.next_actor(['Нина','Лев'], 2) == 'Лев'
    assert theatre.next_actor(['Нина'], 2) == 'Нина'


def test_prompt_echo():
    answers = iter(['Одна законченная реплика.', 'Студия сегодня закрывается.'])
    def echo(*args, **kwargs):
        return next(answers)
    theatre = Theatre({'large': echo}, 'large')
    assert theatre.generate('large','actor','Актер','Одна законченная реплика.') == ['Студия сегодня закрывается.']
    assert theatre.log[0]['reason'] == 'копирование инструкции или контекста'
