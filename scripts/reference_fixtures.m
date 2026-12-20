% CDP test inputs for a MATLAB or GNU Octave process. Only call unmodified
% functions in the detached checkout. The Python driver checks their outputs.
reference = getenv('CDP_MATLAB_REFERENCE');
destination = getenv('CDP_RUNTIME_RESULT');
output = struct('version', version(), 'errors', struct());
if exist('OCTAVE_VERSION', 'builtin')
    output.engine = 'octave';
    stats = getenv('CDP_OCTAVE_STATS');
    if isempty(stats)
        pkg('load', 'statistics');
    else
        addpath(genpath(stats), '-end');
    end
    randg('state', 15441);
else
    output.engine = 'matlab';
end
dirs = {'effect', 'utilities', 'parameters', 'likelihood', 'missing', 'concentration'};
for i = 1:numel(dirs)
    addpath(fullfile(reference, dirs{i}), '-begin');
end
adapter = getenv('CDP_OCTAVE_ADAPTER');
if ~isempty(adapter)
    addpath(adapter, '-begin');
end
names = {'compute_effect_binary','compute_effect_continuous', ...
         'compute_psi_rd_stats','compute_psi_rr_stats','computeloglike_binary', ...
         'computeloglike_continous','update_missing','update_sigma2s_betas', ...
         'update_continuouscovs_params','update_alpha_theta'};
for i = 1:numel(names)
    output.functions.(names{i}) = which(names{i});
end
output.distributions = {which('gamrnd'), which('randsample'), which('quantile')};

% Identical covariate densities on the two paths remove predictive X noise.
counts = [3; 2];
z = [1 1 1; 1 1 1; 1 1 1; 2 1 1; 2 1 1];
tiny = 1e-24;
M = 80;
rng(2093, 'twister');
simulated = randsample(1:3, M, true, [counts; tiny] / (5+tiny));
output.counts = [sum(simulated==1), sum(simulated==2), sum(simulated==3)];
prefix = {zeros(5,1), 5, 1, 0, z, 2, ones(2,1), ones(2,1), counts, counts, counts};
suffix = {[log(4) 0; log(3/7) 0], [0.5; 0.5], [], [], tiny, tiny, tiny, ...
          zeros(1,3), eye(3), zeros(1,2), eye(2), 0.5, 0, 2, 1, 1, 1, ...
          M, zeros(2,3), zeros(2,2)};
beta = [-log(4) log(36) 0; log(2/3) log(9/4) 0];
try
    rng(2093, 'twister');
    [output.rr, output.rd] = compute_effect_binary(prefix{:}, beta, suffix{:});
catch err
    output.errors.binary = err.message;
    output.errors.binary_line = err.stack(1).line;
end
try
    rng(2093, 'twister');
    output.ate = compute_effect_continuous(prefix{:}, [1 2 0; -1 0.5 0], suffix{:});
catch err
    output.errors.continuous = err.message;
    output.errors.continuous_line = err.stack(1).line;
end

try
    [a,b,c,d] = compute_psi_rd_stats(2.5, [NaN 1:80]);
    output.rd_stats = [a,b,c,d];
    [a,b,c,d] = compute_psi_rr_stats(2.5, [NaN 1:80]);
    output.rr_stats = [a,b,c,d];
catch err
    output.errors.summary = err.message;
end

% Both outcomes share the same T and mixed X design.
try
    T = [0;1;0;1;0];
    X = [0 1.2; 1 -0.7; 0 0; 1 0.8; 0 0.4];
    beta = [0.2 1.5 -0.2 0.1; -0.5 0.35 0.15 1.1];
    treatment = [-0.7 0.1 1.2; 0.5 0.2 -0.4];
    common = {[ones(5,1) T X], [ones(5,1) X], 1, 1, z, 2, ones(2,1), ones(2,1), beta};
    features = {treatment, [0.3;0.75], [0.1;0.6], [2;0.5]};
    output.ll_binary = computeloglike_binary(T, X, [1;0;0;1;1], common{:}, features{:});
    output.ll_continuous = computeloglike_continous(T, X, [2;-1;0.2;1;0.9], ...
                                                  common{:}, [1.4;0.9], features{:});
catch err
    output.errors.likelihood = err.message;
end

try
    n = 100000;
    T = ones(n,1);
    X = zeros(n,1);
    fixed = {[T T X], 1, 1, 0, T, ones(n,3), 1, 1, 1, ...
             [-log(4) 0 2*log(4)], 0.4, [], []};
    rng(9011, 'twister');
    first = update_missing(T, X, zeros(n,1), fixed{:});
    rng(9011, 'twister');
    second = update_missing(T, X, ones(n,1), fixed{:});
    output.missing = [mean(first), mean(second), sum(first ~= second)];
catch err
    output.errors.imputation = err.message;
end
disp('Finished effect, likelihood and imputation fixtures');

rng(15441, 'twister');
try
    values = zeros(12000, 2);
    for i=1:size(values,1)
        [s, b] = update_sigma2s_betas([1;3], ones(2,1), ones(2,3), 1, 0, 0.25, 1, 1);
        values(i,:) = [b, 1/s];
    end
    output.gaussian = [mean(values(:,1)), var(values(:,1)), mean(values(:,2))];
catch err
    output.errors.gaussian = err.message;
end
disp('Finished Gaussian fixture');
try
    values = zeros(5000, 4);
    for i=1:size(values,1)
        [m, s] = update_continuouscovs_params([1 3], 0, 2, [1 1 1], 1, 1, 1, 2, 1, 0.5, 0);
        values(i,:) = [s, (m-4/3)./sqrt(s/1.5)];
    end
    output.singleton = [sum(values(:,1) ~= values(:,2)), mean(1./values(:,1)), ...
                        mean(values(:,3:4)), var(values(:,3:4))];
catch err
    output.errors.singleton = err.message;
end
disp('Finished singleton fixture');
try
    values = zeros(50000,1);
    for i=1:size(values,1)
        values(i) = update_alpha_theta(1, 2, 2, 2, 1);
    end
    output.concentration = mean(values);
catch err
    output.errors.concentration = err.message;
end
fid = fopen(destination, 'w');
assert(fid >= 0);
fprintf(fid, '%s\n', jsonencode(output));
fclose(fid);
disp('Finished CDP runtime checks');
