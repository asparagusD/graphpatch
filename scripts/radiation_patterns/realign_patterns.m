function realign_patterns(list_file, data_dir, out_file, N, walk)
%REALIGN_PATTERNS  Second pass for antennas whose new peak gain differs clearly from the saved one.
%
%  On the coarse 12x12 and 15x15 meshes the solver reacts to rounding, so a narrow resonance can lie a few
%  tens of MHz beside the saved one. Each listed antenna is rebuilt as in generate_patterns_25x25.m, S11 is solved
%  every 10 MHz within +-200 MHz of the saved resonance and every 2.5 MHz around the best point, and the pattern is
%  taken at the lowest S11 found. With walk = true (45x45, where every S11 point takes about half a minute) it starts at
%  the saved resonance and follows the falling S11 in steps of 20, 10 and 5 MHz instead, up to 200 MHz away.
%
%  list_file: one antenna per line: sample_idx <tab> relative path
%  Output:    directivity_dBi (37 x 72 x n), sample_idx, saved_freq_GHz, solved_freq_GHz, s11_dB, saved_gain_dBi, peak_dBi

if nargin < 5, walk = false; end
warning('off', 'all');
set(groot, 'DefaultFigureVisible', 'off');
px = 25 * 1.295e-3 / N;  half = px * 1.011 / 2;  az = 0:5:355;  el = -90:5:90;
sub    = dielectric('Name', 'Air', 'EpsilonR', 1, 'Thickness', 4.3e-3);
ground = antenna.Rectangle('Length', 60e-3, 'Width', 60e-3);
feed   = [(round(N/2) - N/2 - 0.5) * px, (round(0.25*N) - N/2 - 0.5) * px, 1, 3];
fid = fopen(list_file, 'r');  J = textscan(fid, '%d %s', 'Delimiter', '\t');  fclose(fid);  n = numel(J{1});
S = struct('sample_idx', double(J{1}), 'saved_freq_GHz', nan(n,1), 'solved_freq_GHz', nan(n,1), 's11_dB', nan(n,1), ...
           'saved_gain_dBi', nan(n,1), 'peak_dBi', nan(n,1), 'directivity_dBi', zeros(numel(el), numel(az), n, 'single'));
for q = 1:n
    D = load(fullfile(data_dir, J{2}{q}), 'patch_pattern', 'resonant_freqs', 'res_gains');
    [r, c] = find(D.patch_pattern == 1);  P = repmat(polyshape, 1, numel(r));
    for k = 1:numel(r)
        x = (c(k) - N/2 - 0.5) * px;  y = (r(k) - N/2 - 0.5) * px;
        P(k) = polyshape([x-half, x+half, x+half, x-half], [y-half, y-half, y+half, y+half]);
    end
    shape = union(P);
    ant = pcbStack('Name', 'PixelPatch', 'BoardShape', ground, 'BoardThickness', 4.3e-3, ...
                   'Layers', {antenna.Polygon('Vertices', shape.Vertices), sub, ground}, ...
                   'FeedLocations', feed, 'FeedViaModel', 'square', 'FeedDiameter', px / 2);
    mesh(ant, 'MaxEdgeLength', (3e8/4e9) / 10);
    f0 = D.resonant_freqs(1);
    if walk
        [f, low] = walk_to_dip(ant, f0);  i = 1;
    else
        f = max(1, f0-0.2) : 0.01 : min(4, f0+0.2);
        [~, i] = min(abs(rfparam(sparameters(ant, f * 1e9, 50), 1, 1)));
        f = max(1, f(i)-0.0075) : 0.0025 : min(4, f(i)+0.0075);
        s = 20 * log10(abs(rfparam(sparameters(ant, f * 1e9, 50), 1, 1)));  [low, i] = min(s);
    end
    d = pattern(ant, f(i) * 1e9, az, el, 'Type', 'directivity');
    S.saved_freq_GHz(q) = f0;  S.solved_freq_GHz(q) = f(i);  S.s11_dB(q) = low;  S.saved_gain_dBi(q) = D.res_gains(1);
    S.peak_dBi(q) = max(d(:));  S.directivity_dBi(:, :, q) = max(d, -100);
    fprintf('%d of %d: sample %d, shift %+.0f MHz, S11 %.1f dB, gain %+.3f dB from the saved one, %s\n', q, n, S.sample_idx(q), 1000 * (f(i) - f0), low, S.peak_dBi(q) - S.saved_gain_dBi(q), char(datetime('now', 'Format', 'HH:mm')));
end
S.azimuth_deg = az;  S.elevation_deg = el;  save(out_file, '-struct', 'S', '-v7');
end

function [f, low] = walk_to_dip(ant, f0)
known = containers.Map('KeyType', 'double', 'ValueType', 'double');
f = f0;  low = level(f);
for step = [0.02 0.01 0.005]
    moved = true;
    while moved
        moved = false;
        for g = round([f-step, f+step], 6)
            if g < 1 || g > 4 || abs(g - f0) > 0.2 + 1e-9, continue; end
            v = level(g);
            if v < low, f = g;  low = v;  moved = true;  break; end
        end
    end
end
    function v = level(g)
        k = round(g * 1e6);
        if ~isKey(known, k), known(k) = 20 * log10(abs(rfparam(sparameters(ant, g * 1e9, 50), 1, 1))); end
        v = known(k);
    end
end
