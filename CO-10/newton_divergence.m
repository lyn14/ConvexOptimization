%% Newton's method without a line search can DIVERGE
%
%  Three constructed one-dimensional optimization problems for which the pure
%  Newton iteration
%
%       x_{k+1} = x_k - f'(x_k) / f''(x_k)
%
%  fails, plus the damped version that repairs it.
%
%  (1) MAIN COUNTEREXAMPLE (convex, with a unique minimizer!)
%
%          minimize  f(x) = (1 + x^2)^(3/5)   on R,
%
%      f'(x)  = (6/5) x (1+x^2)^(-2/5)
%      f''(x) = (6/5) (1+x^2)^(-7/5) (1 + x^2/5)  >  0,
%
%      so f is smooth and strictly convex, with a unique global minimizer
%      x* = 0 and f* = 1.  The pure Newton step is
%
%          x_{k+1} = x_k - f'(x_k)/f''(x_k) = - 4 x_k^3 / (5 + x_k^2),
%
%      hence |x_{k+1}/x_k| = 4 x_k^2/(5+x_k^2), which is > 1 exactly when
%      |x_k| > sqrt(5/3) = 1.2910.  Consequently:
%          |x_0| <  sqrt(5/3)  ->  x_k -> 0     (local, superlinear)
%          |x_0| =  sqrt(5/3)  ->  2-cycle  x_{k+1} = -x_k
%          |x_0| >  sqrt(5/3)  ->  |x_k| grows by a factor -> 4,
%                                   x_k changes sign every step,
%                                   f(x_k) -> +inf.
%      Cause: f grows only like |x|^(6/5) < |x|^2 as |x| -> inf, so the
%      Hessian decays faster than the gradient can vanish; the Newton step
%      overshoots by a factor 5 and never comes back.
%
%  (2) f(x) = sqrt(1+x^2):  convex, but inf f = 1 is not attained (there is
%      no minimizer).  Newton gives x_{k+1} = -x_k^3, so |x_k| = |x_0|^(3^k):
%      oscillation with super-exponential growth (overflow in 6 steps).
%
%  (3) f(x) = x^4/4 - x^2/2 (non-convex; minima at x = +-1, local maximum at
%      x = 0).  From x_0 = 0.01 Newton "converges" to 0, i.e. to a local
%      MAXIMUM, because f''(0) = -1 < 0: the step is not a descent direction.

clc; clear all; close all;

dataDir = fileparts(mfilename('fullpath'));   % figures go next to this script
if isempty(dataDir)
    dataDir = pwd;
end

prob1 = mkProb('(1+x^2)^{3/5}', ...
               @(x) (1 + x.^2).^(3/5), ...
               @(x) (6/5) * x .* (1 + x.^2).^(-2/5), ...
               @(x) (6/5) * (1 + x.^2).^(-7/5) .* (1 + x.^2/5), ...
               10, 1);
prob2 = mkProb('sqrt(1+x^2)', ...
               @(x) sqrt(1 + x.^2), ...
               @(x) x ./ sqrt(1 + x.^2), ...
               @(x) (1 + x.^2).^(-3/2), ...
               2, 1);
prob3 = mkProb('x^4/4 - x^2/2', ...
               @(x) x.^4/4 - x.^2/2, ...
               @(x) x.^3 - x, ...
               @(x) 3*x.^2 - 1, ...
               0.01, -0.25);

%% ---------------- (1) the main counterexample -------------------------
fprintf('\n================ (1) minimize (1+x^2)^(3/5),  x0 = 10 ================\n');
fprintf('exact solution: x* = 0, f* = 1\n');

out1  = pureNewton(prob1, 40);                       % pure Newton (diverges)
outD  = dampedNewton(prob1, prob1.x0, 1e-10, 500, 'lambda');   % t = 1/(1+lambda)
outA  = dampedNewton(prob1, prob1.x0, 1e-10, 500, 'armijo');   % backtracking

printIterations('pure Newton (diverges)', out1, prob1, 14);
fprintf('\nlam(x_0)^2 = %.3e   (the Newton decrement explodes)\n', ...
        prob1.g(prob1.x0)^2 / prob1.h(prob1.x0));

fprintf('\npure Newton     : stopped after %d steps, |x_last| = %.4e, f = %.4e\n', ...
        numel(out1.x)-1, abs(out1.x(end)), out1.f(end));
fprintf('damped, t=1/(1+lam): %d steps, x_last = %+.3e, f = %.16g\n', ...
        numel(outD.x)-1, outD.x(end), outD.f(end));
fprintf('damped, backtracking: %d steps, x_last = %+.3e, f = %.16g\n', ...
        numel(outA.x)-1, outA.x(end), outA.f(end));
fprintf('step sizes t_k (backtracking) = %s\n', ...
        mat2str(outA.t(:)', 3));

%% ---------------- (2) convex, but no minimizer exists ------------------
fprintf('\n================ (2) minimize sqrt(1+x^2),  x0 = 2 ===================\n');
fprintf('inf f = 1 is not attained (f(0) = 1 is the minimum!)  -- no minimizer\n');
out2 = pureNewton(prob2, 7);
printIterations('pure Newton', out2, prob2, inf);
fprintf('closed form: x_{k+1} = -x_k^3,  |x_k| = |x_0|^(3^k)\n');

%% ---------------- (3) non-convex: converge to a local maximum ----------
fprintf('\n============ (3) minimize x^4/4 - x^2/2,  x0 = 0.01 ================\n');
fprintf('global minima: x = +-1, f = -0.25;   x = 0 is a local MAXIMUM, f = 0\n');
out3 = pureNewton(prob3, 6);
printIterations('pure Newton', out3, prob3, inf);
fprintf('componentwise check:  f(0) = 0 > f(+-1) = -0.25, so this is no minimizer\n');

%% =================== FIGURE 1: the main counterexample =================
fig1 = figure('Color', 'w', 'Position', [60 80 1500 430], ...
              'Name', 'Newton diverges: (1+x^2)^{3/5}');

% (a) f(x_k) for pure and damped Newton
subplot(1, 3, 1);
kP = (0:numel(out1.x)-1)';
kD = (0:numel(outD.x)-1)';
semilogy(kP, out1.f, 'o-', 'LineWidth', 1.4, 'MarkerSize', 4); hold on;
semilogy(kD, outD.f, 's-', 'LineWidth', 1.4, 'MarkerSize', 4);
yline(prob1.fstar, 'k--', 'f^* = 1');
grid on; box off; xlim([0, max(kP)]);
xlabel('iteration  k'); ylabel('f(x^{(k)})');
title('(a) pure Newton: f(x^{(k)}) \rightarrow \infty');
legend('pure Newton', 'damped Newton', 'f^* = 1', 'Location', 'northwest');

% (b) |x_k|, colour indicating the sign (the iterates alternate)
subplot(1, 3, 2);
yPos = abs(out1.x); yPos(out1.x < 0) = NaN;
yNeg = abs(out1.x); yNeg(out1.x > 0) = NaN;
semilogy(kP, yPos, 'o-', 'Color', [0 0.447 0.741], 'LineWidth', 1.2, 'MarkerSize', 4);
hold on;
semilogy(kP, yNeg, 's-', 'Color', [0.850 0.325 0.098], 'LineWidth', 1.2, 'MarkerSize', 4);
semilogy(kD, abs(outD.x), '^-', 'Color', [0 0 0], 'LineWidth', 1.2, 'MarkerSize', 4);
grid on; box off; xlim([0, max(kP)]);
xlabel('iteration  k'); ylabel('|x^{(k)}|');
title('(b) |x^{(k)}| grows by a factor 4');
legend('x^{(k)} > 0', 'x^{(k)} < 0', 'damped Newton', 'Location', 'northwest');

% (c) mechanism: Newton jumps to the minimizer of the local quadratic model
subplot(1, 3, 3);
xs = linspace(-50, 15, 2000);
x0 = prob1.x0; f0 = prob1.f(x0); g0 = prob1.g(x0); h0 = prob1.h(x0);
qmodel = f0 + g0*(xs - x0) + 0.5*h0*(xs - x0).^2;
plot(xs, prob1.f(xs), 'k-', 'LineWidth', 1.8); hold on;
plot(xs, qmodel, 'r--', 'LineWidth', 1.4);
x1 = x0 - g0/h0;
q1 = f0 + g0*(x1 - x0) + 0.5*h0*(x1 - x0)^2;
plot(x0, f0, 'ko', 'MarkerFaceColor', 'k', 'MarkerSize', 7);
plot(x1, q1, 'r^', 'MarkerFaceColor', 'r', 'MarkerSize', 7);
plot(0, prob1.fstar, 'b*', 'MarkerSize', 13);
ylim([-40, 45]); xlim([-50, 15]); grid on; box off;
xlabel('x'); ylabel('value');
title('(c) x_1 = argmin of the quadratic model');
legend('f(x)', 'model at x_0', 'x_0', 'x_1', 'x^* = 0', 'Location', 'northeast');

exportgraphics(fig1, fullfile(dataDir, 'newton_divergence_main.png'), 'Resolution', 190);

%% =================== FIGURE 2: the other failure modes =================
fig2 = figure('Color', 'w', 'Position', [60 80 1500 430], ...
              'Name', 'Newton failure modes');

% (a) f = sqrt(1+x^2): oscillation with cubic growth
subplot(1, 3, 1);
k2 = (0:numel(out2.x)-1)';
yp = abs(out2.x); yp(out2.x < 0) = NaN;
yn = abs(out2.x); yn(out2.x > 0) = NaN;
semilogy(k2, yp, 'o', 'Color', [0 0.447 0.741], 'MarkerFaceColor', [0 0.447 0.741], ...
         'MarkerSize', 7, 'LineWidth', 1.4);
hold on;
semilogy(k2, yn, 's', 'Color', [0.850 0.325 0.098], 'MarkerFaceColor', [0.850 0.325 0.098], ...
         'MarkerSize', 7, 'LineWidth', 1.4);
for j = 1:numel(out2.x)                       % write the actual values
    text(k2(j)+0.08, abs(out2.x(j))*2.5, sprintf('%+.3g', out2.x(j)), ...
         'FontSize', 8, 'Color', [0.3 0.3 0.3]);
end
grid on; box off; xlim([-0.4, numel(out2.x)-0.4]); ylim([1, 1e85]);
xlabel('iteration  k'); ylabel('|x^{(k)}|');
title('(a) f = sqrt(1+x^2):  x_{k+1} = -x_k^3');
legend('x^{(k)} > 0', 'x^{(k)} < 0', 'Location', 'southeast');

% (b) non-convex f: converges to a local maximum
subplot(1, 3, 2);
xs3 = linspace(-1.7, 1.7, 800);
plot(xs3, prob3.f(xs3), 'k-', 'LineWidth', 1.8); hold on;
plot(out3.x, out3.f, 'mo', 'MarkerFaceColor', 'm', 'MarkerSize', 6);
plot([-1, 1], [-0.25, -0.25], 'bs', 'MarkerFaceColor', 'b', 'MarkerSize', 9);
plot(0, 0, 'r^', 'MarkerFaceColor', 'r', 'MarkerSize', 9);
text(-0.15, 0.44, {'x_0 = 0.01  ->  x_1 = -2.0e-6  ->  x_2 = 0', ...
                   'stops at x = 0, where f''''(0) = -1 < 0'}, 'FontSize', 8);
grid on; box off; xlim([-1.7, 1.7]); ylim([-0.32, 0.72]);
xlabel('x'); ylabel('f(x)');
title('(b) x^4/4 - x^2/2: stops at a local max');
legend('f(x)', 'Newton iterates', 'global minima', 'local maximum', ...
       'Location', 'north', 'NumColumns', 2, 'FontSize', 8);

% (c) the sharp threshold |x_0| = sqrt(5/3)
subplot(1, 3, 3);
starts = [1.00, sqrt(5/3), 1.40, 3.00];
cols   = [0 0.447 0.741; 0.466 0.674 0.188; 0.929 0.694 0.125; 0.850 0.325 0.098];
leg    = cell(1, numel(starts));
for i = 1:numel(starts)
    p = prob1; p.x0 = starts(i);
    o = pureNewton(p, 30);
    semilogy(0:numel(o.x)-1, abs(o.x), 'o-', 'Color', cols(i,:), ...
             'LineWidth', 1.3, 'MarkerSize', 4);
    hold on;
    if i == 2
        leg{i} = sprintf('x_0 = sqrt(5/3),  2-cycle');
    else
        leg{i} = sprintf('x_0 = %.2f', starts(i));
    end
end
grid on; box off; xlabel('iteration  k'); ylabel('|x^{(k)}|');
title('(c) basin of attraction: |x_0| < sqrt(5/3)');
legend(leg, 'Location', 'southeast');

exportgraphics(fig2, fullfile(dataDir, 'newton_divergence_modes.png'), 'Resolution', 190);

%% =================== console summary ===================================
fprintf('\n======================== conclusion ========================\n');
fprintf('(1) f=(1+x^2)^{3/5} is smooth and strictly convex, with the unique\n');
fprintf('    minimizer x*=0, yet pure Newton from x0=10 gives\n');
fprintf('    |x_k| = %.2e -> %.2e -> %.2e ... (x4 each step, sign alternating),\n', ...
        abs(out1.x(1)), abs(out1.x(2)), abs(out1.x(3)));
fprintf('    i.e. it diverges; a line search (damped Newton) converges in %d steps.\n', ...
        numel(outD.x)-1);
fprintf('(2) f=sqrt(1+x^2): x_{k+1}=-x_k^3, super-exponential oscillation.\n');
fprintf('(3) non-convex f: Newton converges to a local maximum (H < 0 there).\n');
fprintf('Take-away: quadratic convergence is LOCAL; global convergence needs a\n');
fprintf('line search (Alg. 9.5) or a trust region.  Figures written to:\n   %s\n', dataDir);


%% ======================================================================
%  local functions
% ======================================================================
function p = mkProb(name, f, g, h, x0, fstar)
p = struct('name', name, 'f', f, 'g', g, 'h', h, 'x0', x0, 'fstar', fstar);
end

function out = pureNewton(p, nIter)
% PURE NEWTON:  x_{k+1} = x_k - f'(x_k)/f''(x_k),  no line search.
x = p.x0;
out.x = x;
out.f = p.f(x);
for k = 1:nIter
    g = p.g(x); h = p.h(x);
    if ~isfinite(h) || h == 0
        break;
    end
    xn = x - g/h;
    if ~isfinite(xn) || abs(xn) > 1e200      % numerical overflow / divergence
        break;
    end
    x = xn;
    out.x(end+1, 1) = x;
    out.f(end+1, 1) = p.f(x);
end
end

function out = dampedNewton(p, x0, tol, maxit, mode)
% DAMPED NEWTON.  mode = 'lambda': t = 1/(1+lambda(x)), lambda^2 = -g*d.
%                  mode = 'armijo': backtracking line search (Alg. 9.5).
x = x0;
out.x = x; out.f = p.f(x); out.t = [];
for k = 1:maxit
    g = p.g(x); h = p.h(x);
    if abs(g) < tol
        break;
    end
    d = -g/h;
    switch mode
        case 'lambda'
            lam2 = -g*d;
            t = 1 / (1 + sqrt(max(lam2, 0)));
        case 'armijo'
            c = 1e-4; rho = 0.5; t = 1;
            while p.f(x + t*d) > p.f(x) + c*t*g*d
                t = rho*t;
                if t < 1e-16
                    break;
                end
            end
        otherwise
            error('unknown mode');
    end
    x = x + t*d;
    out.x(end+1, 1) = x;
    out.f(end+1, 1) = p.f(x);
    out.t(end+1, 1) = t;
end
end

function printIterations(label, out, p, maxRows)
fprintf('\n--- %s ---\n', label);
fprintf('%4s  %+18s  %18s  %12s  %12s  %+14s\n', ...
        'k', 'x_k', 'f(x_k)', '|grad|', 'hess', 'step');
n = numel(out.x);
for k = 1:n
    if k > maxRows
        fprintf('   ...  (%d more iterations)\n', n - maxRows);
        break;
    end
    x = out.x(k);
    if k < n
        step = out.x(k+1) - x;
    else
        step = NaN;
    end
    fprintf('%4d  %+18.8e  %18.8e  %12.4e  %12.4e  %+14.4e\n', ...
            k-1, x, out.f(k), abs(p.g(x)), p.h(x), step);
end
end
