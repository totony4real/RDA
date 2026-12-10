from django.db import models
from django_experiment_tracker import models as tracker_models

from rolling_da.utils import RUN_DIR


class SavedDatasetFile(tracker_models.SharedFile):
    id = models.AutoField(primary_key=True, db_column='shared_dataset_file_id')

    def __str__(self):
        parameter_group_names = (
            tracker_models.ParameterGroup.objects.filter(
                parameter_memberships__saveddatasetfileparameter__in=(
                    self.saveddatasetfileparameter_set.all()
                ),
            )
            .order_by('name')
            .values_list('name', flat=True)
            .distinct()
        )
        tags = self.tags.order_by('value').values_list('value', flat=True)
        return f'{self.alt_id} [{", ".join(tags)}] ({", ".join(parameter_group_names)}) {self.name}'


class SavedDatasetFileParameter(tracker_models.ParameterValue):
    id = models.AutoField(primary_key=True, db_column='shared_dataset_file_parameter_id')
    saved_dataset_file = models.ForeignKey(SavedDatasetFile, on_delete=models.CASCADE)

    class Meta:
        constraints = tracker_models.ParameterValue.parameter_value_constraints('saved_dataset_file')


class Experiment(tracker_models.Experiment):
    def __str__(self):
        parameter_group_names = (
            tracker_models.ParameterGroup.objects.filter(
                parameter_memberships__experimentparameter__in=(
                    self.experimentparameter_set.all()
                ),
            )
            .exclude(name='-ungrouped-')
            .order_by('name')
            .values_list('name', flat=True)
            .distinct()
        )
        tags = self.tags.order_by('value').values_list('value', flat=True)
        return f'{self.alt_id} [{", ".join(tags)}] ({", ".join(parameter_group_names)})'

    def run_dir(self):
        return RUN_DIR/self.alt_id


class ExperimentParameter(tracker_models.ParameterValue):
    id = models.AutoField(primary_key=True, db_column='experiment_parameter_id')
    experiment = models.ForeignKey(Experiment, on_delete=models.CASCADE)

    class Meta:
        constraints = tracker_models.ParameterValue.parameter_value_constraints('experiment')
