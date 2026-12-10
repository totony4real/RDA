import json
from pathlib import Path

from django.apps import AppConfig
from django.db import transaction
from django.db.models.signals import post_migrate


def create_parameters_and_groups(**kwargs):
    from django_experiment_tracker.models import (
        Parameter,
        ParameterGroup,
        ParameterGroupParameter,
    )

    using = kwargs.get('using', 'default')
    definitions_path = Path(__file__).with_name('parameters.json')
    with definitions_path.open() as definitions_file:
        definitions = json.load(definitions_file)

    parameter_definitions = {}
    for definition in definitions['parameters']:
        name = definition['name']
        if name in parameter_definitions:
            raise ValueError(f'Duplicate parameter definition: {name}.')
        parameter_definitions[name] = definition

    groups = definitions['parameter_groups']
    group_names = set()
    for group_definition in groups:
        group_name = group_definition['name']
        if group_name in group_names:
            raise ValueError(f'Duplicate parameter group definition: {group_name}.')
        group_names.add(group_name)

        membership_names = [
            membership['name'] for membership in group_definition['parameters']
        ]
        duplicate_memberships = {
            name for name in membership_names if membership_names.count(name) > 1
        }
        if duplicate_memberships:
            names = ', '.join(sorted(duplicate_memberships))
            raise ValueError(
                f"Parameter group {group_name!r} has duplicate parameters: {names}."
            )
        undefined_parameters = set(membership_names) - parameter_definitions.keys()
        if undefined_parameters:
            names = ', '.join(sorted(undefined_parameters))
            raise ValueError(
                f"Parameter group {group_name!r} references "
                f"undefined parameters: {names}."
            )

    with transaction.atomic(using=using):
        parameters = {}
        for name, definition in parameter_definitions.items():
            parameters[name], _ = (
                Parameter.objects.using(using).get_or_create(
                    name=name,
                    defaults={
                        'description': definition['description'],
                        'data_type': definition['type'],
                    },
                )
            )

        parameter_groups = {}
        for definition in groups:
            name = definition['name']
            parameter_groups[name], _ = (
                ParameterGroup.objects.using(using).get_or_create(
                    name=name,
                    defaults={'description': definition['description']},
                )
            )

        for group_definition in groups:
            group_name = group_definition['name']
            group = parameter_groups[group_name]
            for membership_definition in group_definition['parameters']:
                parameter_name = membership_definition['name']
                ParameterGroupParameter.objects.using(using).get_or_create(
                    parameter_group=group,
                    parameter=parameters[parameter_name],
                    defaults={
                        'parameter_default_value': membership_definition['default'],
                    },
                )


class RollingDaConfig(AppConfig):
    default_auto_field = 'django.db.models.BigAutoField'
    name = 'rolling_da'

    def ready(self):
        post_migrate.connect(
            create_parameters_and_groups,
            sender=self,
            dispatch_uid='rolling_da.create_parameters_and_groups',
        )
