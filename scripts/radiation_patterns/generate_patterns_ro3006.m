function generate_patterns_ro3006(list_file, data_dir, out_file, N, check)
%GENERATE_PATTERNS_RO3006  Full-sphere gain patterns of the inset-fed RO3006 antennas (N = 12 or 35).
%
%  Every antenna is rebuilt from its saved patch_pattern with the geometry of alternate_inset_RO3006.m (12x12) and
%  alternate_inset_RO3006_35x35.m: RO3006 (6.15, 1.27 mm, loss tangent 0.002), 17.5 um copper, 60 x 60 mm ground, 50-ohm
%  inset line with a strip feed at the board edge, mesh lambda/10 at 4 GHz. It is solved at its saved resonance only.
%  check = true also solves S11 at the two frequencies nearest the dip that the generator itself had solved.
%
%  list_file: one antenna per line: sample_idx <tab> file name
%  Output:    gain_dBi (37 x 72 x n; elevation x azimuth), efficiency (mean linear gain over the sphere),
%             sample_idx, freq_GHz, peak_gain_dBi, saved_gain_dBi (corrected: the generator subtracted the efficiency
%             twice), saved_efficiency, seconds, and with check: s11_freq_GHz, s11_dB, saved_s11_dB

if nargin < 5, check = false; end
warning('off', 'all');  set(groot, 'DefaultFigureVisible', 'off');
px = 25 * 1.295e-3 / N;  half = px * 1.011 / 2;  h = 1.27e-3;  er = 6.15;
A  = (50/60)*sqrt((er+1)/2) + ((er-1)/(er+1))*(0.23 + 0.11/er);  wh = 8*exp(A) / (exp(2*A) - 2);    % Hammerstad, 50 ohm
if wh > 2, B = 377*pi / (100*sqrt(er));  wh = (2/pi) * (B - 1 - log(2*B - 1) + ((er-1)/(2*er)) * (log(B - 1) + 0.39 - 0.61/er)); end
W = wh * h;  sub = dielectric('Name', 'RO3006', 'EpsilonR', er, 'LossTangent', 0.0020, 'Thickness', h);
ground = antenna.Rectangle('Length', 60e-3, 'Width', 60e-3);  copper = metal('Copper');  copper.Thickness = 17.5e-6;
depth = 3;  if N ~= 12, depth = round(8.1 / (px * 1e3)); end                                         % notch depth in pixel rows
y_end = (depth + 1 - N/2 - 0.5) * px;  line = polyshape([-W/2 W/2 W/2 -W/2], [-30e-3 -30e-3 y_end y_end]);
feed = [0, -30e-3 + W/2 + 0.1e-3, 1, 3];  pool = cell(N, N);
for r = 1:N
    for c = 1:N
        x = (c - N/2 - 0.5) * px;  y = (r - N/2 - 0.5) * px;  pool{r, c} = polyshape([x-half, x+half, x+half, x-half], [y-half, y-half, y+half, y+half]);
    end
end
grid_GHz = linspace(1, 4, 201);  solved = 1:20:201;                                                  % 1.0, 1.3 ... 4.0 GHz: on both the coarse sweep and the saved grid
az = 0:5:355;  el = -90:5:90;  w = cosd(el(:));  w([1 end]) = (1 - cosd(2.5)) / (2 * sind(2.5));  w = repmat(w, 1, numel(az));  w = w / sum(w(:));
fid = fopen(list_file, 'r');  J = textscan(fid, '%d %s', 'Delimiter', '\t');  fclose(fid);  n = numel(J{1});
S = struct('sample_idx', double(J{1}), 'gain_dBi', zeros(37, 72, n, 'single'));  z = nan(n, 1);
[S.efficiency, S.freq_GHz, S.peak_gain_dBi, S.saved_gain_dBi, S.saved_efficiency, S.seconds] = deal(z);
[S.s11_freq_GHz, S.s11_dB, S.saved_s11_dB] = deal(nan(n, 2));  S.failed = cell(n, 1);
for q = 1:n
    t0 = tic;
    try
        D = load(fullfile(data_dir, J{2}{q}));  assert(isequal(size(D.patch_pattern), [N N]) && ~isempty(D.resonant_freqs), 'not a working antenna of this grid');
        [~, k] = max(-interp1(grid_GHz, D.S11_dB, D.resonant_freqs));  f = D.resonant_freqs(k);
        shape = union([pool{D.patch_pattern == 1}, line]);
        ant = pcbStack('Name', 'PixelPatchInset', 'BoardShape', ground, 'BoardThickness', h, 'Layers', {antenna.Polygon('Vertices', shape.Vertices), sub, ground}, ...
                       'FeedLocations', feed, 'FeedViaModel', 'strip', 'FeedDiameter', W, 'Conductor', copper);
        mesh(ant, 'MaxEdgeLength', (3e8/4e9) / 10);  t_mesh = toc(t0);
        g = pattern(ant, f * 1e9, az, el, 'Type', 'gain');  assert(isequal(size(g), [37 72]) && ~any(isnan(g(:))), 'invalid pattern');
        S.seconds(q) = toc(t0);  S.gain_dBi(:, :, q) = max(g, -100);  S.freq_GHz(q) = f;  S.peak_gain_dBi(q) = max(g(:));  S.efficiency(q) = sum(w(:) .* 10.^(g(:)/10));
        S.saved_gain_dBi(q) = D.res_gains(k) - 10*log10(D.res_effs(k)/100);  S.saved_efficiency(q) = D.res_effs(k)/100;  extra = '';
        if check
            [~, o] = sort(abs(grid_GHz(solved) - f));  p = sort(solved(o(1:2)));  s = 20*log10(abs(squeeze(rfparam(sparameters(ant, grid_GHz(p) * 1e9, 50), 1, 1)))).';
            S.s11_freq_GHz(q, :) = grid_GHz(p);  S.s11_dB(q, :) = s;  S.saved_s11_dB(q, :) = D.S11_dB(p);
            extra = sprintf(', S11 at %.1f / %.1f GHz: %.4f / %.4f (saved %.4f / %.4f)', grid_GHz(p), s, D.S11_dB(p));
        end
        fprintf('sample %d, %.3f GHz: %.1f s (mesh %.1f s), peak gain %.2f dBi (saved %.2f), efficiency %.3f (saved %.3f)%s\n', S.sample_idx(q), f, S.seconds(q), t_mesh, S.peak_gain_dBi(q), S.saved_gain_dBi(q), S.efficiency(q), S.saved_efficiency(q), extra);
    catch ME
        S.failed{q} = ME.message;  fprintf('sample %d FAILED: %s\n', S.sample_idx(q), ME.message);
    end
    clear ant shape
end
S.azimuth_deg = az;  S.elevation_deg = el;  tmp = [out_file(1:end-4) '.tmp.mat'];  save(tmp, '-struct', 'S', '-v7');  movefile(tmp, out_file, 'f');
end
