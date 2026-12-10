from collections import defaultdict
import hashlib
import numbers
import os
import sys
import uuid
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent


#: Experiment run directories are ``RUN_DIR/<alt_id>``; the database stores no run paths.
#: Change this to your own storage location.
RUN_DIR = Path('/data/rolling-da/runs')


def initialize_django_in_notebook(settings_module='project.settings', project_dir=BASE_DIR):
    # Add the project root to the sys.path so you can import your Django app modules
    sys.path.append(str(project_dir))

    # Set your settings module and allow async operations
    os.environ.setdefault('DJANGO_SETTINGS_MODULE', settings_module)
    os.environ.setdefault('DJANGO_ALLOW_ASYNC_UNSAFE', 'true')

    import django
    django.setup()


def experiment_alt_id_to_dict(alt_id):
    import rolling_da.models
    params = defaultdict(dict)
    for ep in (
        rolling_da.models.ExperimentParameter.objects
        .filter(experiment__alt_id=alt_id)
        .select_related(
            'definition__parameter_group',
            'definition__parameter',
        )
        .all()
    ):
        definition = ep.definition
        params[definition.parameter_group.name][
            definition.parameter.name
        ] = ep.parse()
    if not len(params):
        raise ValueError(f'Experiment with {alt_id=} does not exist, or has no parameters.')
    return dict(params)


def file_dataset_alt_id_to_dict(alt_id):
    import rolling_da.models
    params = defaultdict(dict)
    for ep in (
        rolling_da.models.SavedDatasetFileParameter.objects
        .filter(saved_dataset_file__alt_id=alt_id)
        .select_related(
            'definition__parameter_group',
            'definition__parameter',
        )
        .all()
    ):
        definition = ep.definition
        params[definition.parameter_group.name][
            definition.parameter.name
        ] = ep.parse()
    if not len(params):
        raise ValueError(f'Shared dataset file with {alt_id=} does not exist, or has no parameters.')
    return dict(params)


def saved_dataset_file_path(alt_id):
    import rolling_da.models

    try:
        saved_file = rolling_da.models.SavedDatasetFile.objects.get(alt_id=alt_id)
    except rolling_da.models.SavedDatasetFile.DoesNotExist as exc:
        raise ValueError(f'Unknown saved dataset alternative ID: {alt_id}') from exc
    path = BASE_DIR/saved_file.path
    if not path.exists():
        raise FileNotFoundError(f'Saved dataset {alt_id} does not exist: {path}')
    return path


def write_new_file(path, write):
    """Write a file that must not exist, leaving nothing behind if writing fails.

    ``write`` writes to a temporary file beside ``path``, which is then linked into
    place only if ``path`` still does not exist.

    Parameters
    ----------
    path : path-like
        File to create.
    write : callable
        Called with the temporary file, open for writing in binary mode.

    Raises
    ------
    FileExistsError
        If ``path`` exists, before or after writing.
    """
    path = Path(path)
    if path.exists():
        raise FileExistsError(f'{path} exists')
    temporary = path.with_name(f'.{path.name}.{uuid.uuid4().hex}.tmp')
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        with os.fdopen(descriptor, 'wb') as file:
            write(file)
        os.link(temporary, path)
    finally:
        temporary.unlink()


def str_to_rng_seed(s):
    sha256 = hashlib.sha256(s.encode('utf-8')).hexdigest()
    return int(sha256, 16) & ((1 << 128) - 1)


_KIND_NAMES = {int: 'an integer', float: 'a number', bool: 'a boolean', str: 'a string'}
# django_experiment_tracker's Parameter.PLACEHOLDER: a group default with no value.
PLACEHOLDER = '???'


def forecast_experiment_alt_id(parameters):
    """The forecast experiment DiffDA trains on and corrects, or ``None``.

    ``dataset_sources->forecast_experiment_alt_id`` names it; a missing value or the
    placeholder means the experiment is not DiffDA.

    Parameters
    ----------
    parameters : mapping
        Experiment parameter groups.

    Returns
    -------
    str or None
        Forecast experiment identifier, or None when not configured.
    """
    value = (parameters.get('dataset_sources') or {}).get('forecast_experiment_alt_id')
    return None if value in (None, PLACEHOLDER) else value


def parameter(parameters, group, name, kind=None):
    """Return ``parameters[group][name]``, raising ``ValueError`` naming the field.

    ``kind`` is one of ``int``, ``float``, ``bool`` or ``str``. Booleans are not
    accepted as numbers, and integers are accepted as floats.

    Parameters
    ----------
    parameters : mapping
        Experiment parameter groups.
    group, name : str
        Group and parameter names.
    kind : type or None, optional
        Required value type; None returns the value without type checking.

    Returns
    -------
    object
        Parameter value.

    Raises
    ------
    ValueError
        If the parameter is missing or has an invalid type.
    """
    try:
        value = parameters[group][name]
    except (KeyError, TypeError):
        raise ValueError(f'Missing parameter {group}->{name}') from None
    if kind is None:
        return value
    if kind is float:
        valid = isinstance(value, numbers.Real) and not isinstance(value, bool)
    elif kind is int:
        valid = isinstance(value, numbers.Integral) and not isinstance(value, bool)
    else:
        valid = isinstance(value, kind)
    if not valid:
        raise ValueError(
            f'Parameter {group}->{name} must be {_KIND_NAMES[kind]}, got {value!r}'
        )
    return value
