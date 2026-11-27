%% Problem 2: Newton's method with backtracking line search
%
%  minimize   f(x) = (10*x1^2 + x2^2)/2 + 5*log(1 + exp(-x1 - x2)),
%  starting from x0 = (0,0)', stopping when ||grad f(x)||_2 < 1e-8.
%
%  Newton direction with backtracking line search (Boyd, Alg. 9.5 and 9.1):
%
%      dx = -Hess f(x) \ grad f(x);          % Newton direction
%      t = 1;
%      while f(x + t*dx) > f(x) + alpha * t * grad f(x)'*dx
%          t = beta * t;                     % backtrack
%      end
%      x = x + t*dx.
%
%  The problem statement leaves alpha and beta free; we take alpha = 0.01 and
%  beta = 0.5 (the values Boyd uses for the Newton examples).
%
%  Derivatives.  With  s = x1 + x2,  sig = 1/(1+exp(-s)),  tau = 1 - sig:
%
%      f(x)      = 5*x1^2 + 0.5*x2^2 + 5*log(1 + exp(-s)),
%      grad f(x) = [ 10*x1 - 5*tau ;  x2 - 5*tau ],
%      Hess f(x) = [ 10 + c ,  c ;  c , 1 + c ],   c = 5*tau*sig >= 0.
%
%  Because c >= 0, Hess f(x) is positive definite for every x: f is strongly
%  convex and the Newton direction is always a descent direction.  The
%  minimizer satisfies 10*x1 = x2 = 5*tau, i.e. x* ~ (0.11246719, 1.12467185)
%  with f* ~ 1.9697255747.
%
%  Output: q2_trajectory.png  (trajectory of x^(k) in the x1-x2 plane, with a
%                              zoom on the last iterations near x*)
%          q2_logf.png        (log f(x^(k)) versus k)

clc; clear all; close all;

dataDir = fileparts(mfilename('fullpath'));   % figures next to this script
if isempty(dataDir)
    dataDir = pwd;
end

%% --------------------------- problem data -----------------------------
x0    = [0; 0];
alpha = 0.01;         % backtracking parameters (self-chosen)
beta  = 0.5;
tol   = 1e-8;         % stop when ||grad f(x)||_2 < tol
maxit = 200;

%% ---------------- check the analytic derivatives ----------------------
h = 1e-6;
xt = [0.31; -0.47];
gt = gradfC(xt);
tt = zeros(2, 1);
for j = 1:2
    e = zeros(2, 1); e(j) = h;
    tt(j) = (objfC(xt + e) - objfC(xt - e)) / (2*h);
end
Ht = zeros(2, 2);
for j = 1:2
    e = zeros(2, 1); e(j) = h;
    Ht(:, j) = (gradfC(xt + e) - gradfC(xt - e)) / (2*h);
end
fprintf('\n=========== Problem 2: Newton + backtracking ===========\n');
fprintf('check of the analytic derivatives at x = (0.31, -0.47):\n');
fprintf('   max |grad (analytic) - grad (finite diff)| = %.3e\n', max(abs(gt - tt)));
fprintf('   max |Hess (analytic) - Hess (finite diff)| = %.3e\n', max(max(abs(hessfC(xt) - Ht))));

%% --------------------- Newton method + line search --------------------
X = x0;
F = objfC(x0);
G = norm(gradfC(x0));
T  = zeros(0, 1);     % accepted step sizes
NB = zeros(0, 1);     % number of backtracking steps
EIG = zeros(0, 1);    % smallest eigenvalue of the Hessian

x = x0;
for k = 1:maxit
    g = gradfC(x);
    if norm(g) < tol
        break;
    end
    H = hessfC(x);
    eigmin = min(eig(H));
    dx = -H \ g;                 % Newton direction
    t = 1; nb = 0;
    while objfC(x + t*dx) > objfC(x) + alpha*t*(g'*dx)
        t = beta*t;              % backtracking line search
        nb = nb + 1;
        if nb > 200, break; end
    end
    x = x + t*dx;
    X(:, end+1) = x;
    F(end+1, 1) = objfC(x);
    G(end+1, 1) = norm(gradfC(x));
    T(end+1, 1)  = t;
    NB(end+1, 1) = nb;
    EIG(end+1, 1) = eigmin;
end
iters = size(X, 2) - 1;
fstar = F(end);              % f(x^(T)) is our estimate of f*

%% ------------------------------ report --------------------------------
fprintf('\nalpha = %.2f, beta = %.2f,  stopping rule ||grad f||_2 < %g\n', alpha, beta, tol);
fprintf('iterations  : %d\n', iters);
fprintf('x^(T)       : ( %+.10f , %+.10f )\n', X(1, end), X(2, end));
fprintf('f(x^(T))    : %.12f\n', F(end));
fprintf('||grad||_2  : %.3e\n', G(end));

fprintf('\n  k        x1             x2            f(x^(k))       f(x^(k))-f*   ||grad||     t_k   #bt  eig_min(H)\n');
for k = 0:iters
    if k == 0
        fprintf('%3d  %+13.9f  %+13.9f  %14.10f  %+11.2e  %10.3e  %6s %4s  %+9.3e\n', ...
                0, X(1,1), X(2,1), F(1), F(1)-fstar, G(1), '-', '-', min(eig(hessfC(X(:,1)))));
    else
        fprintf('%3d  %+13.9f  %+13.9f  %14.10f  %+11.2e  %10.3e  %6.4f %4d  %+9.3e\n', ...
                k, X(1,k+1), X(2,k+1), F(k+1), F(k+1)-fstar, G(k+1), T(k), NB(k), EIG(k));
    end
end

fprintf('\nt = 1 is accepted at every iteration: %s\n', mat2str(all(T == 1)));
fprintf('f is strictly decreasing            : %s\n', mat2str(all(diff(F) < 0)));
fprintf('\nobserved order of convergence (e_k = ||grad f(x^(k))||):\n');
for k = 2:iters-1
    fprintf('   log(e_%d)/log(e_%d) = %.2f\n', k+1, k, log(G(k+2))/log(G(k+1)));
end
fprintf('   close to 2 => quadratic convergence (e_k: %.2e -> %.2e -> %.2e)\n', G(3), G(4), G(end));

%% ------------------------- figure 1: trajectory ------------------------
fig1 = figure('Color', 'w', 'Position', [60 80 1120 500]);

% ---- (a) global view ------------------------------------------------
axA = subplot(1, 2, 1);
xv = linspace(-0.03, 0.34, 371);
yv = linspace(-0.12, 1.34, 371);
[XX, YY] = meshgrid(xv, yv);
FF = 5*XX.^2 + 0.5*YY.^2 + 5*log(1 + exp(-XX - YY));
levels = [1.98, 2.00, 2.05, 2.10, 2.20, 2.35, 2.55, 2.80, 3.10, 3.40];
contour(axA, XX, YY, FF, levels, 'LineColor', [0.72 0.72 0.72], 'LineWidth', 0.7);
hold(axA, 'on');
plot(axA, X(1, :), X(2, :), '-o', 'Color', [0.10 0.40 0.70], 'LineWidth', 1.3, ...
     'MarkerSize', 6, 'MarkerFaceColor', [0.10 0.40 0.70]);
plot(axA, x0(1), x0(2), 'rs', 'MarkerSize', 10, 'MarkerFaceColor', 'r');
plot(axA, X(1,end), X(2,end), 'k*', 'MarkerSize', 14, 'LineWidth', 1.1);
text(axA, x0(1) + 0.012, x0(2) + 0.03, 'k = 0', 'FontSize', 9);
text(axA, X(1,2) + 0.012, X(2,2) - 0.06, 'k = 1', 'FontSize', 9);
text(axA, X(1,end) + 0.006, X(2,end) + 0.055, 'k = 2,3,4', 'FontSize', 9);
grid(axA, 'on'); box(axA, 'off');
xlim(axA, [-0.03 0.34]); ylim(axA, [-0.12 1.34]);
xlabel(axA, 'x_1'); ylabel(axA, 'x_2');
title(axA, sprintf('(a) trajectory x^{(k)},  %d iterations', iters));
hLev  = plot(axA, nan, nan, '-', 'Color', [0.72 0.72 0.72], 'LineWidth', 0.7);
hIter = plot(axA, nan, nan, '-o', 'Color', [0.10 0.40 0.70], 'MarkerSize', 6, ...
             'MarkerFaceColor', [0.10 0.40 0.70]);
hStart = plot(axA, nan, nan, 'rs', 'MarkerSize', 9, 'MarkerFaceColor', 'r');
hStar  = plot(axA, nan, nan, 'k*', 'MarkerSize', 13);
legend(axA, [hLev hIter hStart hStar], {'level sets of f', 'Newton iterates', ...
        'x^{(0)} = (0,0)', 'x^*'}, 'Location', 'southeast', 'FontSize', 8);

% ---- (b) zoom near x* ------------------------------------------------
axB = subplot(1, 2, 2);
xzv = linspace(0.11210, 0.11280, 241);
yzv = linspace(1.12280, 1.12520, 241);
[XZ, YZ] = meshgrid(xzv, yzv);
FZ = 5*XZ.^2 + 0.5*YZ.^2 + 5*log(1 + exp(-XZ - YZ));
zlev = [1.9697256, 1.9697260, 1.969730, 1.969760, 1.969826, 1.969990];
contour(axB, XZ, YZ, FZ, zlev, 'LineColor', [0.72 0.72 0.72], 'LineWidth', 0.7);
hold(axB, 'on');
kz = 2:iters;   % the last steps (k = 2, 3, 4)
plot(axB, X(1, kz+1), X(2, kz+1), '-o', 'Color', [0.10 0.40 0.70], 'LineWidth', 1.3, ...
     'MarkerSize', 7, 'MarkerFaceColor', [0.10 0.40 0.70]);
plot(axB, X(1,end), X(2,end), 'k*', 'MarkerSize', 15, 'LineWidth', 1.1);
text(axB, X(1,3) + 0.00002, X(2,3) - 0.00014, 'k = 2', 'FontSize', 8.5);
text(axB, X(1,end) + 0.00003, X(2,end) + 0.00014, 'k = 3, 4 = x^*', 'FontSize', 8.5);
grid(axB, 'on'); box(axB, 'off');
xlim(axB, [0.11210 0.11280]); ylim(axB, [1.12280 1.12520]);
xlabel(axB, 'x_1'); ylabel(axB, 'x_2');
title(axB, '(b) zoom near x^* (the last steps)');
exportgraphics(fig1, fullfile(dataDir, 'q2_trajectory.png'), 'Resolution', 190);

%% ---------------------- figure 2: log f(x^(k)) vs k -------------------
fig2 = figure('Color', 'w', 'Position', [60 80 1120 480]);

% (a) the requested semilog plot of f(x^(k))
axA2 = subplot(1, 2, 1);
semilogy(axA2, 0:iters, F, '-o', 'Color', [0.10 0.40 0.70], 'LineWidth', 1.4, ...
         'MarkerSize', 6, 'MarkerFaceColor', [0.10 0.40 0.70]);
grid(axA2, 'on'); box(axA2, 'off');
xlim(axA2, [-0.25, iters + 0.25]);
xlabel(axA2, 'iteration  k'); ylabel(axA2, 'f(x^{(k)})  (log scale)');
title(axA2, sprintf('(a) f(x^{(k)}) vs k (semilog),  f^* = %.10f', fstar));
text(axA2, 1.25, 3.25, sprintf('f(x^{(0)}) = %.4f  ->  f(x^{(1)}) = %.4f\nf(x^{(1)}) - f^* = %.1e', ...
     F(1), F(2), F(2)-fstar), 'FontSize', 8.5, 'VerticalAlignment', 'top');

% (b) the error f(x^(k)) - f^* on a log scale: shows quadratic convergence
axB2 = subplot(1, 2, 2);
err = F - fstar;
semilogy(axB2, 0:iters-1, err(1:iters), '-o', 'Color', [0.10 0.40 0.70], 'LineWidth', 1.4, ...
         'MarkerSize', 6, 'MarkerFaceColor', [0.10 0.40 0.70]);
grid(axB2, 'on'); box(axB2, 'off');
xlim(axB2, [-0.25, iters - 0.75]);
ylim(axB2, [1e-16, 10]);
xlabel(axB2, 'iteration  k'); ylabel(axB2, 'f(x^{(k)}) - f^*  (log scale)');
title(axB2, '(b) error on a log scale (superlinear decrease)');
text(axB2, 0.35, 1e-9, sprintf('%.1e -> %.1e -> %.1e -> %.1e\nthe error is roughly squared at every step', ...
     err(1), err(2), err(3), err(4)), 'FontSize', 8.5, 'VerticalAlignment', 'top');
exportgraphics(fig2, fullfile(dataDir, 'q2_logf.png'), 'Resolution', 190);

fprintf('\nfigures written to:\n   %s\n', dataDir);

%% ======================================================================
%  local functions
% ======================================================================
function y = objfC(x)
% objective f(x) = (10*x1^2 + x2^2)/2 + 5*log(1 + exp(-x1 - x2))
s = x(1) + x(2);
y = 5*x(1)^2 + 0.5*x(2)^2 + 5*log(1 + exp(-s));
end

function g = gradfC(x)
s   = x(1) + x(2);
sig = 1 / (1 + exp(-s));
tau = 1 - sig;                  % tau = e^{-s}/(1+e^{-s}) = 1/(1+e^{s})
g   = [10*x(1) - 5*tau; x(2) - 5*tau];
end

function H = hessfC(x)
s   = x(1) + x(2);
sig = 1 / (1 + exp(-s));
c   = 5*sig*(1 - sig);
H   = [10 + c, c; c, 1 + c];
end
