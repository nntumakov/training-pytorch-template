# Verification

## Locked CPU profiles

The tests used temporary data and output paths. CLI cases exercised the public entry points with disabled W&B. Writer adapter tests mocked SDK calls.

| Python | Extras | Unit | Integration | End-to-end | Full discovery |
| --- | --- | --- | --- | --- | --- |
| 3.10.19 | dev,tuning | 30 passed | 24 passed | 4 passed | 58 passed |
| 3.11.14 | dev,tuning | 30 passed | 24 passed | 4 passed | 58 passed |
| 3.12.3 | dev,tuning | 30 passed | 24 passed | 4 passed | 58 passed |
| 3.12.3 | dev | | | | 51 passed, 7 Optuna cases skipped |

All four discovery commands completed under each tuning environment. The environments were installed with `uv sync --locked`. The style checker scanned 64 first-party Python files and stubs and found zero comment tokens.

## Acceptance evidence

| Tasks | Test or check | Evidence |
| --- | --- | --- |
| 1.1 | `test_project_sources_follow_comment_policy`, direct token scan, development guide | The scan includes unstaged first-party sources. The guide describes scope and valid directives. |
| 1.2 | `test_diagnostics_use_physical_lines_and_continue_to_later_files`, `test_strings_headers_and_directives_are_accepted`, `test_precommit_checks_all_named_files_without_import_shadowing` | Mixed files produce independent diagnostics, including the invalid byte on physical line 5001 and invalid encoding declarations. The isolated pre-commit test includes `token.py`. |
| 2.1 | `test_criterion_tracks_pass_mode_and_preserves_validation_statistics`, `test_custom_fields_gradient_hooks_and_tracker_substitution`, `test_baseline_loads_pre_migration_parameter_keys`, `test_custom_writer_and_plain_modules_through_hydra` | Both modes follow train, validation, train. Validation runs with no gradients or BatchNorm state change. Gradients, hooks, strict loading, and plain modules remain exercised. |
| 2.2 | `test_unlabelled_losses_use_explicit_or_unit_weights`, `test_custom_loss_weights_drive_selection_and_partition_hooks`, `test_scalar_and_batch_reductions_and_snapshot_order` | Both reported losses on uneven batches yield 5/3 by count and 2 with equal batch weights. The training workflow selects by the expected validation loss and records it in the checkpoint. |
| 2.3 | `test_resume_restores_compatible_loss_and_accepts_changed_and_legacy_recipes` | Both checkpoint kinds store loss state. The first resumed training batch sees the expected state under matching, changed, and legacy recipes. |
| 2.4 | `test_alternate_trackers_run_real_passes`, `test_validation_logs_the_returned_snapshot_once`, tracker unit suite | Three caller-supplied trackers receive observations. The same tracker starts fresh across evaluation partitions and validation shares one snapshot with the writer. |
| 2.5 | `test_custom_loss_weights_drive_selection_and_partition_hooks` | The documented command runs a Hydra example with named inputs and outputs. Its custom metric reports three observations and the validation hook receives the final short batch and actual split name. |
| 2.6 | `test_custom_ensemble_is_evaluated_and_returned_in_memory`, `test_fit_failure_escapes_without_evaluation` | Fit precedes evaluation, both stages use the same ensemble object, and a fitting error propagates unchanged. |
| 3.1 | `test_writer_gets_resolved_private_metadata_and_closes_before_evaluation` | An interpolated scheduler field is numeric and writer changes to its copy cannot affect the recipe or scheduler. Final evaluation sees the writer already closed. |
| 3.2 | Writer unit suite | Online and offline fresh and resumed Comet constructors, missing SDK, metadata rollback and original error precedence are checked. W&B disabled mode and forwarding are covered. |
| 3.3 | `test_all_due_checkpoints_survive_the_first_upload_failure`, `test_failed_checkpoint_write_preserves_previous_file` | The first failing upload leaves both local checkpoint files readable. The writer closes once and the upload error reaches the caller. |
| 4.1 | Separate `tests/unit`, `tests/integration` and `tests/e2e` discovery | The 39 existing cases are still discovered. The added subprocess cases run in independent fixture checkouts with timeouts and output capture. |
| 4.2 | `test_default_concat_recipe_runs_three_updates_and_all_validation_examples`, `test_train_resume_and_inference_match_python` | The standard recipe takes three optimizer updates, counts 15 validation examples during training, and creates test data only at standalone inference. The one-batch CLI and Python cases match. |
| 4.3 | `test_train_resume_and_inference_match_python`, `test_changed_optimizer_or_scheduler_restores_weights_with_two_fresh_states`, `test_interruption_after_a_completed_epoch_leaves_a_resumable_checkpoint` | Independent Adam and StepLR expectations, changed settings, and actual interruption then resume are exercised. |
| 4.4 | `test_train_resume_and_inference_match_python`, `test_weight_only_initialization_accepts_bare_and_wrapped_weights` | Original and resumed commits, tracked patches, original snapshot bytes, shared run ID, and both weight-only formats are checked. |
| 5.1 | `test_two_uneven_partitions_match_known_predictions_and_macro_accuracy`, `test_evaluation_rejects_invalid_splits_and_can_skip_export` | Known class pairs and CPU artifact ordering produce independently calculated partition accuracies of 0.75 and 0.25. |
| 5.2 | `test_invalid_search_is_rejected_before_training` | Invalid budgets, directions, splits, metrics, paths and distributions leave the training entry point, candidate outputs, evaluator and data untouched. |
| 5.3 | `test_tuning_matches_python_selection_and_metrics`, `test_study_minimizes_loss_using_hydra_categorical_space`, `test_study_preserves_history_on_invalid_scores_and_interrupt`, `test_study_scores_validation_and_returns_the_evaluated_winner` | Every successful candidate's snapshot, training state and objective agree with its own journal entry. Direction, final scores, interrupted history, and held-out access are covered. |
| 5.4 | `test_tuning_cli_failure_leaves_journal_without_opening_held_out_data` | The command exits unsuccessfully with a search error, all failed records remain readable, and no held-out cache is created. |
| 6.1 | Locked profile matrix above | All supported interpreters and all discovery layers ran. Only Optuna cases were skipped in the dev profile. |
| 6.2 | Ruff lint and format, ty, shared comment checker and pre-commit on the working-tree paths, strict OpenSpec, `git diff --check` | Static checks covered the new paths. The documented component example passed and the CLI tests inspected the expected checkpoint, snapshot, predictions and study artifacts. |

## Final consistency pass

All component base classes are defined in `abstract.py` and exported through the owning package. `test_base_classes_are_exported_by_their_component_packages` checks that convention. All eight project-local Hydra targets resolve by their configured paths.

Full CPU discovery passed 59 tests on Python 3.10.19, 3.11.14, and 3.12.3 with `dev,tuning`. Python 3.12.3 with `dev` passed 52 tests and skipped the seven Optuna cases.
