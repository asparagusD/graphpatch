function generate_patterns_25x25(job_file, data_dir, out_dir, N)
%GENERATE_PATTERNS_25X25  Full-sphere radiation patterns for the 25x25 air antennas, or another N x N grid.
%
%  Do not run this directly: start run_patterns_25x25.py, which splits the dataset
%  into blocks, runs several MATLAB processes and resumes after an interruption.
%
%  Every antenna is rebuilt from its saved patch_pattern with the geometry of
%  alternate.m (V3.1.0): air, h = 4.3 mm, 60 x 60 mm ground, square via feed, mesh lambda/10
%  at 4 GHz. No S11 sweep is run: the antenna is solved only at
%    - every saved resonance (kind = 1), or
%    - the frequency of the lowest saved S11 if it has none (kind = 2).
%
%  job_file: text file with one antenna per line: block <tab> sample_idx <tab> relative path
%  Output:   out_dir/patterns_<block>.mat, one row / page per pattern:
%    directivity_dBi  37 x 72 x n single   (elevation x azimuth); equals gain, as the antenna is lossless
%    elevation_deg    -90:5:90             (90 = straight up, away from the ground plane)
%    azimuth_deg      0:5:355
%    sample_idx       0-based position in the sorted file list = sample_<i>.pt of the 25x25 graphs
%    seed, freq_GHz, kind, at_sweep_edge (1 = frequency is 1 or 4 GHz, so not a true resonance)
%    s11_dB, saved_gain_dBi (NaN if none), peak_dBi
%    sphere_mean      mean linear directivity over the sphere; 1 for a correct pattern
%    failed_sample_idx, failed_message

warning('off', 'all');
set(groot, 'DefaultFigureVisible', 'off');
if nargin < 4, N = 25; end
px = 25 * 1.295e-3 / N;                    % every grid has the same 32.375 mm patch
half = px * 1.011 / 2;
feed_width = 1e-3;                         % 25x25: the toolbox default
if N ~= 25, feed_width = px / 2; end       % the other grids were generated with a feed half a pixel wide
sub    = dielectric('Name', 'Air', 'EpsilonR', 1, 'Thickness', 4.3e-3);
ground = antenna.Rectangle('Length', 60e-3, 'Width', 60e-3);
feed   = [(round(N/2) - N/2 - 0.5) * px, (round(0.25*N) - N/2 - 0.5) * px, 1, 3];
pool   = cell(N, N);
for r = 1:N
    for c = 1:N
        x = (c - N/2 - 0.5) * px;  y = (r - N/2 - 0.5) * px;
        pool{r, c} = polyshape([x-half, x+half, x+half, x-half], [y-half, y-half, y+half, y+half]);
    end
end
grid_GHz = linspace(1, 4, 201);
az = 0:5:355;  el = -90:5:90;
w  = cosd(el(:));  w([1 end]) = (1 - cosd(2.5)) / (2 * sind(2.5));       % solid angle of each elevation ring
w  = repmat(w, 1, numel(az));  w = w / sum(w(:));

fid = fopen(job_file, 'r');  J = textscan(fid, '%d %d %s', 'Delimiter', '\t');  fclose(fid);
for b = unique(J{1}, 'stable').'
    target = fullfile(out_dir, sprintf('patterns_%05d.mat', b));
    if isfile(target), continue; end
    rows = find(J{1} == b).';  t0 = tic;  n = 0;
    S = struct('sample_idx', [], 'seed', [], 'freq_GHz', [], 'kind', [], 'at_sweep_edge', [], 's11_dB', [], ...
               'saved_gain_dBi', [], 'peak_dBi', [], 'sphere_mean', []);
    P = zeros(numel(el), numel(az), 0, 'single');  failed_sample_idx = [];  failed_message = {};
    for q = rows
        try
            D = load(fullfile(data_dir, J{3}{q}), 'patch_pattern', 'S11_dB', 'resonant_freqs', 'res_gains');
            assert(isequal(size(D.patch_pattern), [N N]) && numel(D.S11_dB) == 201, 'not an antenna file of this grid');
            f = D.resonant_freqs(:).';  g = D.res_gains(:).';  kind = 1;
            if isempty(f)
                [~, k] = min(D.S11_dB);  f = grid_GHz(k);  g = NaN;  kind = 2;
            end
            shape = union([pool{D.patch_pattern == 1}]);
            ant = pcbStack('Name', 'PixelPatch', 'BoardShape', ground, 'BoardThickness', 4.3e-3, ...
                           'Layers', {antenna.Polygon('Vertices', shape.Vertices), sub, ground}, ...
                           'FeedLocations', feed, 'FeedViaModel', 'square', 'FeedDiameter', feed_width);
            mesh(ant, 'MaxEdgeLength', (3e8/4e9) / 10);
            page = zeros(numel(el), numel(az), numel(f), 'single');
            for i = 1:numel(f)
                d = pattern(ant, f(i) * 1e9, az, el, 'Type', 'directivity');
                assert(isequal(size(d), [numel(el) numel(az)]) && ~any(isnan(d(:))), 'invalid pattern');
                page(:, :, i) = max(d, -100);                        % exact nulls would be -Inf
            end
            seed = sscanf(regexp(J{3}{q}, '\d+(?=\.mat$)', 'match', 'once'), '%d');
            for i = 1:numel(f)                                       % stored only when every frequency worked
                n = n + 1;  P(:, :, n) = page(:, :, i);  d = double(page(:, :, i));
                [~, k] = min(abs(grid_GHz - f(i)));
                S.sample_idx(n, 1) = J{2}(q);  S.seed(n, 1) = seed;  S.freq_GHz(n, 1) = f(i);  S.kind(n, 1) = kind;
                S.at_sweep_edge(n, 1) = k == 1 || k == 201;  S.s11_dB(n, 1) = D.S11_dB(k);  S.saved_gain_dBi(n, 1) = g(i);
                S.peak_dBi(n, 1) = max(d(:));  S.sphere_mean(n, 1) = sum(w(:) .* 10.^(d(:)/10));
            end
        catch ME
            failed_sample_idx(end+1, 1) = J{2}(q);  failed_message{end+1, 1} = ME.message; %#ok<AGROW>
        end
        clear ant shape
    end
    S.directivity_dBi = P;  S.azimuth_deg = az;  S.elevation_deg = el;
    S.failed_sample_idx = failed_sample_idx;  S.failed_message = failed_message;
    tmp = sprintf('%s.%d.tmp.mat', target(1:end-4), feature('getpid'));
    save(tmp, '-struct', 'S', '-v7');  movefile(tmp, target, 'f');   % a block file is always complete
    fprintf('block %05d: %d patterns, %d failed, %.0f s\n', b, n, numel(failed_sample_idx), toc(t0));
end
end
