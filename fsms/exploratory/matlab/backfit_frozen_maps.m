function result = backfit_frozen_maps(manifest_csv, hierarchy_dir, output_dir)
%BACKFIT_FROZEN_MAPS Exploratory: apply already-fitted participant microstate maps to extra recordings.
%
%   result = backfit_frozen_maps(manifest_csv, hierarchy_dir, output_dir)
%
%   NOT part of the registered analysis. Nothing is fitted and nothing is written inside the hierarchy
%   folder: for every record of manifest_csv (participant, condition, group, file_path) the participant's
%   existing solution (<hierarchy_dir>/participants/<participant>/participant_solution.mat) is backfitted to
%   the recording's GFP peaks with the same preprocessing configuration the hierarchy used, and the ordered
%   state changes are written to <output_dir>/transition_cache in the format of the registered caches.
%   <output_dir>/transition_index.csv lists the records; <output_dir>/backfit_audit.json the fitted labels.
%   A record whose cache already exists for the same file is not recomputed.
%
%   hierarchy_dir is the inner folder (<hierarchy_root>/hierarchy). This file lives outside fsms/matlab on
%   purpose, so that it does not change the fingerprint of the registered microstate stage.

    fsms_paths();
    util = microstate_utilities();
    hierarchy_dir = char(string(hierarchy_dir));
    output_dir = char(string(output_dir));
    cache_dir = fullfile(output_dir, 'transition_cache');
    if ~isfolder(cache_dir), mkdir(cache_dir); end

    solution_file = fullfile(hierarchy_dir, 'global', 'global_solution.mat');
    if ~isfile(solution_file), error('FSMS:RequiredFileMissing', 'Missing %s', solution_file); end
    S = load(solution_file, 'cfg', 'common_labels', 'common_chanlocs');
    cfg = S.cfg;
    common_can = util.canonical_channel_labels(S.common_labels);
    common_pos = util.positions_from_chanlocs(S.common_chanlocs, numel(S.common_labels));
    fit_labels = fsms_global_fit_labels(hierarchy_dir);
    n_states = numel(fit_labels);

    [records, ~] = fsms_read_manifest(manifest_csv);
    index_parts = cell(height(records), 1);
    n_rebuilt = 0;
    fits = containers.Map('KeyType', 'char', 'ValueType', 'any');
    for i = 1:height(records)
        participant = char(records.participant(i));
        if ~isKey(fits, participant)
            participant_file = fullfile(hierarchy_dir, 'participants', fsms_clean_key(participant), 'participant_solution.mat');
            if ~isfile(participant_file)
                error('FSMS:RequiredFileMissing', 'Participant %s has no fitted solution.', participant);
            end
            loaded = load(participant_file, 'Fit');
            if size(loaded.Fit.centers, 1) ~= n_states || ...
                    ~isequal(string(loaded.Fit.template_alignment.labels(:)), fit_labels(:))
                error('FSMS:ParticipantLabelOrder', 'Participant %s does not match the global labels.', participant);
            end
            fits(participant) = loaded.Fit;
        end
        record_fit = fits(participant);
        cache_file = fullfile(cache_dir, sprintf('%04d_%s_%s_transitions.mat', i, ...
            fsms_clean_key(records.participant(i)), fsms_clean_key(records.condition(i))));
        transition = [];
        if isfile(cache_file)
            loaded = load(cache_file, 'transition');
            if strcmp(fsms_path_key(loaded.transition.file_path), fsms_path_key(records.file_path(i))) && ...
                    isequal(single(record_fit.centers), loaded.transition.fit_centers)
                transition = loaded.transition;
            end
        end
        if isempty(transition)
            request = struct('command', 'timestamped_transitions', ...
                'file_path', char(records.file_path(i)), 'common_can', {common_can}, ...
                'common_pos', common_pos, 'cfg', cfg, 'fit', record_fit, 'validate_full_backfit', false);
            [transition, ~] = fit_microstate_hierarchical_dataset(request);
            transition.fit_centers = single(record_fit.centers);
            transition.fit_labels = cellstr(fit_labels(:));
            transition.manifest_index = double(i);
            fsms_atomic_save(cache_file, struct('transition', transition));
            n_rebuilt = n_rebuilt + 1;
        end
        index_parts{i} = table(double(i), records.participant(i), records.condition(i), records.group(i), ...
            records.file_path(i), string(cache_file), double(transition.sfreq), double(transition.n_samples), ...
            double(numel(transition.peak_sample)), double(numel(transition.transition_sample)), ...
            'VariableNames', {'manifest_index','participant','condition','group','file_path','cache_file', ...
            'sfreq','n_samples','n_gfp_peaks','n_state_changes'});
        if mod(i, 25) == 0 || i == height(records)
            fprintf('[%d/%d] records backfitted with frozen maps (%d computed)\n', i, height(records), n_rebuilt);
        end
    end
    index = vertcat(index_parts{:});
    fsms_atomic_writetable(index, fullfile(output_dir, 'transition_index.csv'));
    fsms_write_json(fullfile(output_dir, 'backfit_audit.json'), struct('fit_labels', {cellstr(fit_labels(:))}, ...
        'K', n_states, 'n_records', height(records), 'n_computed', n_rebuilt, 'hierarchy_dir', hierarchy_dir, ...
        'registered', false));
    result = struct('n_records', height(records), 'n_computed', n_rebuilt, 'output_dir', output_dir);
end
