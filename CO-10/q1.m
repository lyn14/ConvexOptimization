%% Problem 1: gradient descent with backtracking line search
%
%  minimize   f(x) = 1/2 x' A x,   A = diag(1, 100),   x = (x1, x2)' in R^2,
%
%  starting from x0 = (100, 1)'.  The step size is chosen by backtracking
%  line search (Boyd, Alg. 9.1) inside the gradient descent method
%  (Boyd, Alg. 9.2):
%
%      dx = -grad f(x);
%      t = 1;
%      while f(x + t*dx) > f(x) + alpha * t * grad f(x)'*dx
%          t = beta * t;
%      end
%      x = x + t*dx;
%
%  with alpha = 0.4, beta = 0.5.
%
%  For this quadratic  grad f(x) = A x,  Hess f = A,  the unique minimizer is
%  x* = (0,0)' with f* = 0.  The condition number is kappa = 100, so the level
%  sets of f are extremely elongated ellipses and the iterates oscillate
%  across the "narrow valley" (x2 direction) while crawling slowly along the
%  "long valley" (x1 direction).
%
%  The problem statement does not fix a stopping criterion; we stop when
%  ||grad f(x)||_2 <= 1e-6 (then f(x) is of order 1e-13).
%
%  Output: q1_trajectory.png  (2-D trajectory of {x^(k)} + level sets)
%          q1_logf.png        (semilog plot of f(x^(k)) versus k)

clc; clear all; close all;

dataDir = fileparts(mfilename('fullpath'));   % figures next to this script
if isempty(dataDir)
    dataDir = pwd;
end

%% --------------------------- problem data -----------------------------
A     = diag([1, 100]);
f     = @(x) 0.5 * x' * A * x;
gradf = @(x) A * x;
x0    = [100; 1];

alpha = 0.4;          % backtracking parameters
beta  = 0.5;
tol   = 1e-6;         % stopping tolerance on ||grad f||_2
maxit = 20000;

%% --------------------- gradient descent + line search ------------------
X = x0;               % 2 x (iters+1): iterates
F = f(x0);            % (iters+1) x 1: objective values
T = zeros(0, 1);      % step sizes t_k

x = x0;
x = x(:);
for k = 1:maxit
    g = gradf(x);
    if norm(g) <= tol
        break;
    end
    dx = -g;                       % descent direction
    t  = 1;                        % each line search starts at t = 1
    nback = 0;
    while f(x + t*dx) > f(x) + alpha * t * (g' * dx)
        t = beta * t;              % backtrack
        nback = nback + 1;
        if nback > 200, break; end
    end
    x = x + t*dx;
    X(:, end+1) = x;
    F(end+1, 1) = f(x);
    T(end+1, 1) = t;
end
iters = size(X, 2) - 1;
gnorm = sqrt(sum((A*X).^2, 1));    % ||grad f(x_k)||_2 for all k

%% ------------------------------ report --------------------------------
fprintf('\n=========== Problem 1: gradient descent + backtracking ===========\n');
fprintf('f(x) = 1/2 x''A x,  A = diag(1,100),  x0 = (100,1)'',  alpha = %.2f, beta = %.2f\n', alpha, beta);
fprintf('stopping rule: ||grad f(x_k)||_2 <= %g   (f* = 0 at x* = (0,0)'')\n', tol);
fprintf('iterations  : %d\n', iters);
fprintf('x^(T)       : ( %+18.10e , %+18.10e )\n', X(1, end), X(2, end));
fprintf('f(x^(T))    : %.6e\n', F(end));
fprintf('||grad||_2  : %.6e\n', gnorm(end));
fprintf('step sizes  : t_k in [%.6g, %.6g], distinct values %s\n', ...
        min(T), max(T), mat2str(unique(T, 'stable')', 4));

fprintf('\n k        x1              x2              f(x^(k))        ||grad||      t_k\n');
printRows(X, F, T, gnorm, [0:9, max(10, iters-4):iters]);
fprintf('\ncheckpoint: k at which ||grad f(x^k)||_2 first drops below\n');
for thr = [1e1, 1e0, 1e-2, 1e-4, 1e-6]
    ik = find(gnorm <= thr, 1) - 1;
    fprintf('   %8.0e :  k = %5d\n', thr, ik);
end
% observed linear rate in the tail (f(x_{k+2}) / f(x_k))
tail = max(1, iters-200):iters-2;
rho = median(F(tail+3) ./ F(tail+1));
fprintf('\nobserved rate of the tail: median f(x_{k+2})/f(x_k) = %.4f\n', rho);
fprintf('theory (steepest descent with exact line search): ((kappa-1)/(kappa+1))^2 = %.4f\n', ...
        ((100-1)/(100+1))^2);
fprintf('step sizes t_k take only a few values, much smaller than 1: the\n');
fprintf('backtracking line search keeps the step inside the Armijo region and\n');
fprintf('the iterates zig-zag across the valley of the quadratic.\n');

%% ------------------------- figure 1: trajectory ------------------------
fig1 = figure('Color', 'w', 'Position', [60 80 900 480]);
ax1 = axes('Parent', fig1, 'Position', [0.075 0.115 0.58 0.79]);

xv = linspace(-115, 115, 461);
yv = linspace(-2.6, 2.6, 261);
[XX, YY] = meshgrid(xv, yv);
FF = 0.5 * (XX.^2 + 100 * YY.^2);
levels = [1 3 10 30 100 300 900 2000 3500 5000];

contour(ax1, XX, YY, FF, levels, 'LineColor', [0.72 0.72 0.72], 'LineWidth', 0.7);
hold(ax1, 'on');
hTraj = plot(ax1, X(1, :), X(2, :), '-', 'Color', [0.30 0.52 0.80], 'LineWidth', 0.5);
markers = 1:50:iters+1;
hMark = plot(ax1, X(1, markers), X(2, markers), 'o', 'MarkerSize', 2.8, ...
             'MarkerFaceColor', [0.05 0.25 0.55], 'MarkerEdgeColor', 'none');
hStart = plot(ax1, x0(1), x0(2), 'rs', 'MarkerSize', 9, 'MarkerFaceColor', 'r');
hStar  = plot(ax1, 0, 0, 'k*', 'MarkerSize', 14, 'LineWidth', 1.0);
grid(ax1, 'on'); box(ax1, 'off');
xlim(ax1, [-108 108]); ylim(ax1, [-2.4 2.4]);
xlabel(ax1, 'x_1'); ylabel(ax1, 'x_2');
title(ax1, sprintf('trajectory of x^{(k)}:  %d iterations, alpha = 0.4, beta = 0.5', iters));
hLev = plot(ax1, nan, nan, '-', 'Color', [0.72 0.72 0.72], 'LineWidth', 0.7);  % legend proxy
legend(ax1, [hLev, hTraj, hMark, hStart, hStar], ...
       {'level sets of f', 'trajectory', 'iterates (every 50)', 'x^{(0)} = (100,1)', 'x^* = (0,0)'}, ...
       'Location', 'eastoutside', 'FontSize', 8);
text(ax1, -100, 1.45, {'the iterates oscillate across the', ...
                       'narrow valley (x_2 direction) while', ...
                       'crawling along the long valley', ...
                       '(x_1 direction), kappa = 100'}, 'FontSize', 8.5);
exportgraphics(fig1, fullfile(dataDir, 'q1_trajectory.png'), 'Resolution', 190);

%% ---------------------- figure 2: f(x^(k)) vs k -----------------------
fig2 = figure('Color', 'w', 'Position', [70 80 780 480]);
ax2 = axes('Parent', fig2, 'Position', [0.11 0.12 0.85 0.80]);
semilogy(ax2, 0:iters, F, '-', 'Color', [0.10 0.40 0.70], 'LineWidth', 1.4);
hold(ax2, 'on');
semilogy(ax2, 0:50:iters, F(1:50:end), 'o', 'MarkerSize', 4, ...
         'MarkerFaceColor', [0.10 0.40 0.70], 'MarkerEdgeColor', 'none');
grid(ax2, 'on'); box(ax2, 'off');
xlabel(ax2, 'iteration  k'); ylabel(ax2, 'f(x^{(k)})   (log scale)');
title(ax2, sprintf('f(x^{(k)}) versus k (semilog);  f(x^{(T)}) = %.2e after %d iterations', F(end), iters));
text(ax2, 45, 1.2e-12, sprintf('straight line on a semilog axis  =>  linear convergence\nmedian f(x_{k+2})/f(x_k) = %.3f  (per step ~ %.3f)\nf^* = 0 at x^* = (0,0)''', rho, sqrt(rho)), ...
     'FontSize', 8.5, 'HorizontalAlignment', 'left');
exportgraphics(fig2, fullfile(dataDir, 'q1_logf.png'), 'Resolution', 190);

fprintf('\nfigures written to:\n   %s\n', dataDir);

%% ======================================================================
%  local functions
% ======================================================================
function printRows(X, F, T, gn, kList)
% print the rows k in kList (objective values, gradient norms, step sizes)
for kk = kList
    if kk <= 0
        fprintf('%3d  %+14.6e  %+14.6e  %14.6e  %12.4e  %8s\n', ...
                0, X(1,1), X(2,1), F(1), gn(1), '-');
    else
        fprintf('%3d  %+14.6e  %+14.6e  %14.6e  %12.4e  %8.4f\n', ...
                kk, X(1,kk+1), X(2,kk+1), F(kk+1), gn(kk+1), T(kk));
    end
end
end
