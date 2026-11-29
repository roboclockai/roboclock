from dataclasses import replace

import pytest

from roboclock.config import load_config
from roboclock.envs.lab.layout import make_layout
from roboclock.tasks.registry import make_task


@pytest.fixture
def task_factory():
    def factory(task_id, **overrides):
        config = load_config()
        task = make_task(task_id, seed=7, config=config)
        task.spec = replace(task.spec, **overrides)
        task.bind(make_layout(task, config))
        return task

    return factory
