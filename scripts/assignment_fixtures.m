% Independent comparisons of two-subject allocations and logistic proposals.
reference = getenv('CDP_MATLAB_REFERENCE');
output = struct('version', version(), 'errors', struct());
if exist('OCTAVE_VERSION', 'builtin')
    output.engine = 'octave';
    stats = getenv('CDP_OCTAVE_STATS');
    if isempty(stats)
        pkg('load', 'statistics');
    else
        addpath(genpath(stats), '-end');
    end
else
    output.engine = 'matlab';
end
dirs = {'clusters', 'parameters', 'utilities'};
for i = 1:numel(dirs)
    addpath(fullfile(reference, dirs{i}), '-begin');
end
names = {'update_cluster_binary', 'update_cluster_continuous', ...
         'update_beta_coeff_bern', 'update_gamma_coeff'};
for i = 1:numel(names)
    output.functions.(names{i}) = which(names{i});
end

% Recreate the proposed vector and uniform, then rewind and call the original.
for kind = 1:2
    if kind == 1
        name = 'beta';
        update = @update_beta_coeff_bern;
        design = [1 0 1 -2; 1 1 1 0; 1 1 0 2; 1 0 1 0.5; 1 1 0 -1];
        current = [0.75 1 1.2 -0.8];
        response = [0;1;0;1;0];
    else
        name = 'gamma';
        update = @update_gamma_coeff;
        design = [1 1 -2; 1 1 0; 1 0 2; 1 1 0.5; 1 0 -1];
        current = [0.1 1.4 0.65];
        response = [0;1;1;0;1];
    end
    try
        d = numel(current);
        center = (1:d) / 5;
        moves = zeros(256, 2*d + 1);
        for i = 1:size(moves,1)
            seed = 4500 + 300*kind + i;
            rng(seed, 'twister');
            proposal = mvnrnd(current, 0.01*eye(d), 1);
            u = rand(1);
            rng(seed, 'twister');
            result = update(center, 4*eye(d), current, design, response);
            moves(i,:) = [proposal u result];
        end
        output.(name) = struct('design',design,'y',response,'current',current,...
                               'center',center,'moves',moves);
    catch err
        output.errors.(name) = sprintf('%s at line %d in %s', ...
                                       err.message,err.stack(1).line,err.stack(1).name);
    end
    disp(['Finished ' name]);
end

X = [0 -1; 1 1];
T = [0;1];
for kind = 1:2
    seed = 7320 + kind;
    rng(seed, 'twister');
    if exist('OCTAVE_VERSION', 'builtin')
        randg('state', seed);
    end
    if kind == 1
        name = 'binary';
        Y = [1;0];
    else
        name = 'continuous';
        Y = [1;-1];
    end
    for depth = 0:3
        test = [name num2str(depth)];
        try
            z = ones(2,3);
            if depth == 0
                alpha = [1/3 1/2 1];
                m = 3;
                repeats = 4000;
            else
                z(2,depth) = 2;
                alpha = 1e-20 * ones(1,3);
                alpha(depth) = 1e20;
                m = 1;
                repeats = 1;
            end
            k = size(unique(z(:,1),'rows'),1);
            l = size(unique(z(:,1:2),'rows'),1);
            h = size(unique(z,'rows'),1);
            beta = zeros(k,4);
            gamma = zeros(l,3);
            piX = ones(h,1)/2;
            if depth > 0
                beta(:,1) = (1:k)'/4;
                gamma(:,1) = -(1:l)'/4;
                piX = (1:h)'/4;
            end
            prefix = {T,X,Y,1,1,z,beta};
            middle = {gamma,piX,zeros(h,1),ones(h,1),alpha(1),alpha(2),alpha(3),m,...
                      zeros(1,4),1e-12*eye(4)};
            tail = {zeros(1,3),1e-12*eye(3),1e10,0,1e10,1,1e10,1e10};
            counts = zeros(1,4);
            for i = 1:repeats
                if kind == 1
                    [labels,b,g,p,mu,s] = update_cluster_binary(prefix{:},middle{:},tail{:});
                else
                    [labels,b,v,g,p,mu,s] = update_cluster_continuous(...
                        prefix{:},ones(k,1),middle{:},1e10,1e10,tail{:});
                    assert(size(v,1) == size(b,1) && all(v(:) > 0));
                end
                assert(size(b,1) == size(unique(labels(:,1),'rows'),1));
                assert(size(g,1) == size(unique(labels(:,1:2),'rows'),1));
                assert(size(p,1) == size(unique(labels,'rows'),1));
                assert(size(p,1) == size(mu,1) && size(p,1) == size(s,1));
                assert(all(isfinite([b(:);g(:);p(:);mu(:);s(:)])));
                assert(all(p(:) > 0 & p(:) < 1) && all(s(:) > 0));
                match = sum(cumprod(double(labels(1,:) == labels(2,:))));
                counts(4-match) = counts(4-match) + 1;
            end
            if depth == 0
                output.(test) = counts;
            else
                output.(test) = struct('counts',counts,'kept',...
                    [isequal(sort(b(:,1)),sort(beta(:,1))),...
                     isequal(sort(g(:,1)),sort(gamma(:,1))),...
                     isequal(sort(p(:)),sort(piX(:)))]);
            end
        catch err
            output.errors.(test) = sprintf('%s at line %d in %s', ...
                                           err.message,err.stack(1).line,err.stack(1).name);
        end
        disp(['Finished ' test]);
    end
end
fid = fopen(getenv('CDP_RUNTIME_RESULT'),'w');
assert(fid >= 0);
fprintf(fid,'%s\n',jsonencode(output));
fclose(fid);
disp('Finished allocation comparisons');
