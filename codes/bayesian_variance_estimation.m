%% EXAMPLE 2: Bayesian Variance Estimation under Misspecified Mean (MBCRB)
% Same scenario as Example 1, but now the variance theta is RANDOM.
%
% Scenario:
%   - Prior:            theta ~ q(theta)  (Inverse-Gamma(alpha,beta))
%   - True data model:  x_m = mu_bar + sqrt(theta)*z_m,  z_m ~ N(0,1)  ->  x_m ~ N(mu_bar, theta)
%   - Assumed model:    x_m ~ N(0, theta)   (mean misspecified as zero)
%   - MML estimator:    theta_hat = (1/M) * sum(x_m^2)
%
% Ingredients (derived analytically):
%   bias            r(theta)  = mu_bar^2
%   score variance  J(theta)  = 1/(2 theta^2) + mu_bar^2/theta^3
%   cross term      Xi(theta) = 1 + 2 mu_bar^2/theta
%   inverse moments m_k       = E[theta^-k]
%
% Bound:
%   MBCRB(mu_bar,M) = (1 + 2 mu_bar^2 m1)^2 / ( M (m2/2 + mu_bar^2 m3) ) + mu_bar^4
%
% Outputs:
%   - Fig. 1: MSE of the MML estimator and MBCRB vs mu_bar
%   - Fig. 2: MSE and MBCRB vs M (the bound saturates at mu_bar^4)
%   - Fig. 3: Single-value prior: MBCRB collapses to MCRB(theta_0) + r^2
%
% No toolboxes needed (the Gamma samples are built from uniform random numbers).

clear; clc; close all;
rng(1);                              % reproducible results

%% 1. Simulation Setup & Parameters
M       = 10;                        % Observations per trial
mu_vec  = -10:1:10;                  % True mean values (mu_bar)
N_mc    = 100000;                    % Monte Carlo trials

% Prior: theta ~ Inverse-Gamma(alpha, beta). alpha must be an integer here.
alpha = 5;  beta = 16;               % E[theta] = beta/(alpha-1) = 4
E_theta  = beta/(alpha-1);
E_theta2 = beta^2/((alpha-1)*(alpha-2));

% Inverse moments m_k = E[theta^-k] = alpha(alpha+1)...(alpha+k-1)/beta^k
m1 = alpha/beta;
m2 = alpha*(alpha+1)/beta^2;
m3 = alpha*(alpha+1)*(alpha+2)/beta^3;

% Sampler: 1/theta ~ Gamma(alpha, rate beta) = sum of alpha Exponential(rate beta)
draw_theta = @(n) 1 ./ ( -sum(log(rand(alpha, n)), 1) / beta );

% MBCRB as a function of (mu, M, m1, m2, m3)
MBCRB = @(mu, M, m1, m2, m3) (1 + 2*mu.^2*m1).^2 ./ (M*(0.5*m2 + mu.^2*m3)) + mu.^4;

%% 2. Fig. 1 - Error vs mu_bar (fixed M)
num_mu       = length(mu_vec);
MSE_emp      = zeros(1, num_mu);     % Empirical MSE  E{(theta_hat - theta)^2}
MSE_exact    = zeros(1, num_mu);     % Exact analytical MSE (sanity check)
MBCRB_theory = zeros(1, num_mu);     % MBCRB(mu_bar, M)
MBCRB_matched = 2/(M*m2) * ones(1, num_mu);   % MBCRB(0, M): no mismatch

fprintf('Running Monte Carlo for Fig. 1 (vs mu_bar)...\n');
for i = 1:num_mu
    mu_bar = mu_vec(i);

    theta = draw_theta(N_mc);                          % 1 x N_mc, theta ~ q(theta)
    X = mu_bar + repmat(sqrt(theta), M, 1) .* randn(M, N_mc);   % x_m ~ N(mu_bar, theta)
    theta_hat = mean(X.^2, 1);                         % MML estimator (assumed zero mean)

    MSE_emp(i)       = mean((theta_hat - theta).^2);
    MSE_exact(i)     = (4*mu_bar^2*E_theta + 2*E_theta2)/M + mu_bar^4;
    MBCRB_theory(i)  = MBCRB(mu_bar, M, m1, m2, m3);
end

figure('Name', 'Fig 1: MSE and MBCRB vs mean');
semilogy(mu_vec, MSE_emp, 'ro-', 'LineWidth', 1.5, 'MarkerSize', 6, 'MarkerFaceColor', 'r'); hold on;
semilogy(mu_vec, MSE_exact, 'k--', 'LineWidth', 1.2);
semilogy(mu_vec, MBCRB_theory, 'gd--', 'LineWidth', 1.5, 'MarkerSize', 6, 'MarkerFaceColor', 'g');
semilogy(mu_vec, MBCRB_matched, 'bs-', 'LineWidth', 1.5, 'MarkerSize', 6, 'MarkerFaceColor', 'b');
grid on;
xlabel('True mean value \bar{\mu}', 'FontSize', 12);
ylabel('MSE & Bounds', 'FontSize', 12);
title('Fig. 1 – MSE of MML estimator and MBCRB vs \bar{\mu}', 'FontSize', 12);
legend('MML (Empirical MSE)', 'MML (Exact MSE)', 'MBCRB(\bar{\mu},M)', 'MBCRB(0,M) (Matched)', ...
       'Location', 'North');
xlim([-10, 10]);

%% 3. Fig. 2 - Error vs M (fixed mu_bar): the bound saturates at mu_bar^4
mu_fix  = 3;
M_vec   = [1 2 5 10 20 50 100 200 500 1000];
N_mc_M  = 20000;                     % Fewer trials: M goes up to 1000
num_M   = length(M_vec);
MSE_M   = zeros(1, num_M);
MBCRB_M = zeros(1, num_M);

fprintf('Running Monte Carlo for Fig. 2 (vs M)...\n');
for i = 1:num_M
    Mi = M_vec(i);
    theta = draw_theta(N_mc_M);
    X = mu_fix + repmat(sqrt(theta), Mi, 1) .* randn(Mi, N_mc_M);
    theta_hat = mean(X.^2, 1);
    MSE_M(i)   = mean((theta_hat - theta).^2);
    MBCRB_M(i) = MBCRB(mu_fix, Mi, m1, m2, m3);
end

figure('Name', 'Fig 2: MSE and MBCRB vs M');
loglog(M_vec, MSE_M, 'ro-', 'LineWidth', 1.5, 'MarkerSize', 6, 'MarkerFaceColor', 'r'); hold on;
loglog(M_vec, MBCRB_M, 'gd--', 'LineWidth', 1.5, 'MarkerSize', 6, 'MarkerFaceColor', 'g');
loglog(M_vec, mu_fix^4 * ones(size(M_vec)), 'k:', 'LineWidth', 1.5);
grid on;
xlabel('Number of observations M', 'FontSize', 12);
ylabel('MSE & Bounds', 'FontSize', 12);
title(sprintf('Fig. 2 – MSE and MBCRB vs M (\\bar{\\mu} = %d)', mu_fix), 'FontSize', 12);
legend('MML (Empirical MSE)', 'MBCRB(\bar{\mu},M)', '\bar{\mu}^4 (bias floor)', 'Location', 'NorthEast');

%% 4. Fig. 3 - Single-value prior: MBCRB collapses to MCRB(theta_0) + r^2
sigma2_true = 4;                     % prior concentrated at theta = sigma2_true
md1 = sigma2_true^-1;  md2 = sigma2_true^-2;  md3 = sigma2_true^-3;   % m_k = sigma^(-2k)

MBCRB_delta = zeros(1, num_mu);      % MBCRB with the single-value prior
MCRB_theory = zeros(1, num_mu);      % MCRB(theta_0) from Example 1
LB_theory   = zeros(1, num_mu);      % MCRB(theta_0) + r^2
MSE_delta   = zeros(1, num_mu);      % Empirical MSE, theta fixed at sigma2_true

fprintf('Running Monte Carlo for Fig. 3 (single-value prior)...\n');
for i = 1:num_mu
    mu_bar = mu_vec(i);
    X = mu_bar + sqrt(sigma2_true) * randn(M, N_mc);
    theta_hat = mean(X.^2, 1);
    MSE_delta(i)   = mean((theta_hat - sigma2_true).^2);
    MBCRB_delta(i) = MBCRB(mu_bar, M, md1, md2, md3);
    MCRB_theory(i) = (2*sigma2_true^2 + 4*sigma2_true*mu_bar^2)/M;
    LB_theory(i)   = MCRB_theory(i) + mu_bar^4;
end
fprintf('Max |MBCRB(single value) - (MCRB + r^2)| = %.3e\n', max(abs(MBCRB_delta - LB_theory)));

figure('Name', 'Fig 3: Single-value prior');
semilogy(mu_vec, MSE_delta, 'ro-', 'LineWidth', 1.5, 'MarkerSize', 6, 'MarkerFaceColor', 'r'); hold on;
semilogy(mu_vec, MBCRB_delta, 'gd--', 'LineWidth', 1.5, 'MarkerSize', 6, 'MarkerFaceColor', 'g');
semilogy(mu_vec, LB_theory, 'k:', 'LineWidth', 2);
grid on;
xlabel('True mean value \bar{\mu}', 'FontSize', 12);
ylabel('MSE & Bounds', 'FontSize', 12);
title('Fig. 3 – Single-value prior: MBCRB = MCRB(\theta_0) + r^2', 'FontSize', 12);
legend('MML (Empirical MSE)', 'MBCRB (single-value prior)', 'MCRB(\theta_0) + r^2 (Example 1)', ...
       'Location', 'North');
xlim([-10, 10]);

%% 5. Sanity check: the bound must never exceed the empirical MSE
fprintf('Fig. 1: min(MSE_emp - MBCRB) = %.3e (should be >= 0)\n', min(MSE_emp - MBCRB_theory));
