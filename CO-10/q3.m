%% Convex Optimization, Week 10 -- Problem 3
%
%   minimize   f(x) = - sum_{i=1}^m log(1 - a_i'*x) - sum_{i=1}^n log(1 - x_i^2)
%
%   with A = [a_1 ... a_m]'  (m-by-n).  Newton's method is used with the
%   step size
%
%       t = 1 / (1 + lambda(x)),    lambda(x) = sqrt(g' * H^{-1} * g),
%
%   where g = grad f(x) and H = Hessian f(x); the iteration stops when
%   lambda(x)^2 < 1e-5.
%
%   Data: A_50.mat  (m = n = 50)  and  A_100.mat  (m = n = 100).
%   Both files store the matrix in a variable named A_50 / A_100.

clc; clear all; close all;

dataDir = fileparts(mfilename('fullpath'));
if isempty(dataDir)
    dataDir = pwd;          % script started from its own folder
end

TOL   = 1e-5;               % stop when lambda(x)^2 < TOL
MAXIT = 1000;               % safety cap on the number of Newton steps
names = {'A_50', 'A_100'};

summary = zeros(numel(names), 4);   % [n, T, p*, ||g(x_T)||]
errors  = cell(1, numel(names));    % keep for the comparison figure
steps   = cell(1, numel(names));

for s = 1:numel(names)
    %% ---- load the data matrix -----------------------------------------
    S  = load(fullfile(dataDir, [names{s} '.mat']));
    fn = fieldnames(S);
    A  = S.(fn{1});                 % the only variable in the file
    [m, n] = size(A);
    fprintf('\n=== %s : m = %d, n = %d, entries in [%.3f, %.3f] ===\n', ...
            names{s}, m, n, min(A(:)), max(A(:)));

    %% ---- damped Newton iteration --------------------------------------
    tic;
    out = newtonBarrier(A, TOL, MAXIT);
    elapsed = toc;

    %% ---- report the numbers -------------------------------------------
    T = out.T;
    fprintf('starting point            x0 = 0\n');
    fprintf('number of Newton steps    T  = %d\n', T);
    fprintf('optimal value             p* = f(x_T) = %.10e\n', out.pstar);
    fprintf('final Newton decrement    lambda(x_T)^2 = %.3e  (< %g)\n', ...
            out.lam2(end), TOL);
    fprintf('final gradient norm       ||grad f(x_T)||_2 = %.3e\n', out.gnorm);
    fprintf('step sizes                t in [%.4f, %.4f]\n', min(out.t), max(out.t));
    if all(diff(out.f) < 0), mono = 'yes'; else, mono = 'no'; end
    fprintf('f strictly decreasing     %s\n', mono);   % sanity check
    fprintf('elapsed time              %.3f s\n', elapsed);
    fprintf('  k      f(x_k)          lambda(x_k)     t_k\n');
    for k = 1:T+1
        if k <= T
            fprintf('%3d  %16.8e  %12.4e  %8.4f\n', ...
                    k-1, out.f(k), out.lam(k), out.t(k));
        else
            fprintf('%3d  %16.8e  %12.4e      --\n', ...
                    k-1, out.f(k), out.lam(k));
        end
    end

    summary(s, :) = [n, T, out.pstar, out.gnorm];
    errors{s} = out.f(1:T) - out.pstar;     % f(x_k) - p*,   k = 0,...,T-1
    steps{s}  = out.t;                      % t_k,           k = 0,...,T-1

    %% ---- plot (a) log(f(x_k) - p*)  and  (b) t_k ----------------------
    nameTeX = strrep(names{s}, '_', '\_');   % escape '_' for the TeX labels
    fig = figure('Color', 'w', 'Position', [100 100 1100 430], ...
                 'Name', sprintf('Problem 3 -- %s', names{s}));

    subplot(1, 2, 1);
    semilogy(0:T-1, errors{s}, 'o-', 'LineWidth', 1.4, 'MarkerSize', 4);
    grid on; box off;
    xlabel('iteration  k');
    ylabel('f(x^{(k)}) - p^*   (log scale)');
    title(sprintf('%s : error (m = n = %d)', nameTeX, n));

    subplot(1, 2, 2);
    plot(0:T-1, steps{s}, 'o-', 'LineWidth', 1.4, 'MarkerSize', 4);
    grid on; box off;
    xlim([-0.4, T - 0.6]); ylim([0, 1.05]);
    xlabel('iteration  k');
    ylabel('step size  t^{(k)}');
    title(sprintf('%s : t^{(k)} = 1/(1 + \\lambda(x^{(k)}))', nameTeX));

    exportgraphics(fig, fullfile(dataDir, sprintf('q3_%s.png', names{s})), ...
                   'Resolution', 200);
end

%% ---- comparison figure: error curves of both problems ------------------
fig2 = figure('Color', 'w', 'Position', [120 120 620 460]);
styles = {'o-', 's-'};
labels = strrep(names, '_', '\_');          % '_' must be escaped for TeX labels
for s = 1:numel(names)
    semilogy(0:numel(errors{s})-1, errors{s}, styles{s}, ...
             'LineWidth', 1.4, 'MarkerSize', 4);
    hold on;
end
set(gca, 'YScale', 'log');
grid on; box off;
xlabel('iteration  k');
ylabel('f(x^{(k)}) - p^*   (log scale)');
title('Newton''s method: error for A\_50 and A\_100');
legend(labels, 'Location', 'southwest');
exportgraphics(fig2, fullfile(dataDir, 'q3_compare.png'), 'Resolution', 200);

%% ---- console summary ---------------------------------------------------
fprintf('\n================ summary ================\n');
fprintf('  problem      n     T        p*                ||grad f(x_T)||\n');
for s = 1:numel(names)
    fprintf('  %-8s %5d %5d  %18.10e   %.3e\n', names{s}, ...
            summary(s,1), summary(s,2), summary(s,3), summary(s,4));
end
fprintf('Figures written to: %s\n', dataDir);


%% =======================================================================
%  Local functions
% =======================================================================
function out = newtonBarrier(A, tol, maxit)
% NEWTONBARRIER  Damped Newton method with t = 1/(1+lambda(x)).
%   The starting point x0 = 0 is strictly feasible, because
%   1 - A*0 = 1 > 0 and 1 - 0.^2 = 1 > 0.

n = size(A, 2);
x = zeros(n, 1);

fhist   = zeros(maxit + 1, 1);
lamhist = zeros(maxit + 1, 1);
thist   = zeros(maxit, 1);

k = 0;
while true
    [f, g, H] = barrierFGH(x, A);
    H  = (H + H') / 2;              % symmetrize (H is symmetric in theory)
    dx = -(H \ g);                  % Newton step
    lam2 = -g' * dx;                % lambda(x)^2 = g' * H^{-1} * g
    lam2 = max(lam2, 0);
    lam  = sqrt(lam2);

    fhist(k+1)   = f;
    lamhist(k+1) = lam;

    if lam2 < tol || k >= maxit
        break;
    end

    t = 1 / (1 + lam);              % damped step length, 0 < t <= 1
    thist(k+1) = t;
    x = x + t * dx;
    k = k + 1;
end

out.T      = k;                     % number of Newton updates
out.x      = x;
out.pstar  = fhist(k+1);
out.gnorm  = norm(g);
out.f      = fhist(1:k+1);
out.lam    = lamhist(1:k+1);
out.lam2   = lamhist(1:k+1).^2;
out.t      = thist(1:k);
end


function [f, g, H] = barrierFGH(x, A)
% BARRIERFGH  Value, gradient and Hessian of the logarithmic barrier.
%
%   f(x)  = -sum log(1 - a_i'*x) - sum log(1 - x_i^2)
%   grad  = A' * (1./(1 - A*x)) + 2*x./(1 - x.^2)
%   Hess  = A' * diag(1./(1 - A*x).^2) * A + diag(2*(1 + x.^2)./(1 - x.^2).^2)

r = 1 - A * x;                      % 1 - a_i'*x,  positive on the domain
q = 1 - x.^2;                       % 1 - x_i^2,   positive on the domain

f = -sum(log(r)) - sum(log(q));
g = A' * (1 ./ r) + 2 * x ./ q;
H = (A' .* (1 ./ r.^2).') * A + diag(2 * (1 + x.^2) ./ q.^2);
end
