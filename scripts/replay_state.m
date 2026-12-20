% Fixed-state verification of the pinned likelihoods and effect calculations.
% All inputs and adapted effect functions are in a private scratch directory.
reference = getenv('CDP_MATLAB_REFERENCE');
if exist('OCTAVE_VERSION', 'builtin')
    stats = getenv('CDP_OCTAVE_STATS');
    if isempty(stats)
        pkg('load', 'statistics');
    else
        addpath(genpath(stats), '-end');
    end
end
folders = {'clusters','parameters','likelihood','utilities'};
for i = 1:numel(folders)
    addpath(fullfile(reference,folders{i}),'-begin');
end
adapter = getenv('CDP_OCTAVE_ADAPTER');
addpath(adapter,'-begin');
s = load(getenv('CDP_STATE_INPUT'));
rng(s.seed,'twister');
if exist('OCTAVE_VERSION', 'builtin')
    randg('state',s.seed);
end

n = size(s.X,1);
[k,kjs,kljs] = computeclusnum(s.z);
[njs,nljs,nhljs] = computenuminclus(s.z,k,kjs,kljs);
base = {s.T,s.X,s.Y,[ones(n,1),s.T,s.X],[ones(n,1),s.X], ...
        s.p1,s.p2,s.z,k,kjs,kljs,s.beta};
terms = {s.gamma,s.prob,s.mu,s.variance};
if s.binary
    ll = computeloglike_binary(base{:},terms{:});
    lf = which('computeloglike_binary');
    ef = which('compute_effect_binary');
else
    ll = computeloglike_continous(base{:},s.sigma2,terms{:});
    lf = which('computeloglike_continous');
    ef = which('compute_effect_continuous');
end
assert(strcmp(fileparts(ef),adapter));
assert(strcmp(fileparts(lf),fullfile(reference,'likelihood')));
runtime = version();
save(getenv('CDP_STATE_COUNTS'),'ll','njs','nljs','nhljs','runtime','ef','lf','-v7');

args = {s.X,n,s.p1,s.p2,s.z,k,kjs,kljs,njs,nljs,nhljs,s.beta,terms{:}, ...
        s.alpha(1),s.alpha(2),s.alpha(3),s.beta0,eye(numel(s.beta0))*s.vbeta, ...
        s.gamma0,eye(numel(s.gamma0))*s.vgamma,s.c0,s.mu0,s.nu0,s.tau0, ...
        s.a0,s.b0,s.M,s.prior_beta,s.prior_gamma};
if s.binary
    [rr,rd] = compute_effect_binary(args{:});
else
    rd = compute_effect_continuous(args{:});
    rr = [];
end
save(getenv('CDP_STATE_RESULT'),'rd','rr','-v7');
