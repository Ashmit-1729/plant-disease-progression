function batch_diag_replace_pairs(healthy_dir, diseased_dir, out_dir)
% batch_diag_replace_pairs(healthy_dir, diseased_dir, out_dir)
% For each healthy image H and diseased image D, do diagonal-replace Hadamard
% mixing (alpha_diag = 0.6) + masked compositing, save outputs to out_dir.
%
% Usage:
% batch_diag_replace_pairs('healthy_images','diseased_images','pair_outputs')

  if nargin < 3 || isempty(out_dir), out_dir = 'pair_outputs'; end
  if ~exist(out_dir, 'dir'), mkdir(out_dir); end

  % params (as requested)
  alpha_diag = 0.6;    % fraction of diagonals to replace
  feather_sigma = 3;   % mask feather in px
  do_denoise = true;   % apply small denoise at end
  N = 128;             % size used for transforms

  % gather image files
  exts = {'*.jpg','*.jpeg','*.png','*.bmp','*.tif','*.tiff'};
  healthy_files = {};
  diseased_files = {};
  for k=1:numel(exts)
    hf = dir(fullfile(healthy_dir, exts{k}));
    df = dir(fullfile(diseased_dir, exts{k}));
    for i=1:numel(hf), healthy_files{end+1} = fullfile(healthy_dir, hf(i).name); end
    for i=1:numel(df), diseased_files{end+1} = fullfile(diseased_dir, df(i).name); end
  end
  if isempty(healthy_files), error('No healthy images found in %s', healthy_dir); end
  if isempty(diseased_files), error('No diseased images found in %s', diseased_dir); end

  % loop over pairs
  for hi = 1:numel(healthy_files)
    Hpath = healthy_files{hi};
    [~, Hname, ~] = fileparts(Hpath);
    try Horig = imread(Hpath); catch, fprintf('Cannot read %s, skipping\n', Hpath); continue; end
    Hrgb = prepare_rgb_resize(Horig, N);

    % compute forward Hadamard coeffs for healthy
    H_TR = fwht2d(double(Hrgb(:,:,1)));
    H_TG = fwht2d(double(Hrgb(:,:,2)));
    H_TB = fwht2d(double(Hrgb(:,:,3)));

    for di = 1:numel(diseased_files)
      Dpath = diseased_files{di};
      [~, Dname, ~] = fileparts(Dpath);
      try Dorig = imread(Dpath); catch, fprintf('Cannot read %s, skipping\n', Dpath); continue; end
      Drgb = prepare_rgb_resize(Dorig, N);

      % forward Hadamard coeffs for diseased
      D_TR = fwht2d(double(Drgb(:,:,1)));
      D_TG = fwht2d(double(Drgb(:,:,2)));
      D_TB = fwht2d(double(Drgb(:,:,3)));

      % ---------------- diagonal replacement (outer-first) ----------------
      total_diags = 2*N - 1;
      D_count = max(1, round(alpha_diag * total_diags));
      offsets = -(N-1):(N-1);
      [~, sort_idx] = sort(abs(offsets), 'descend');
      offsets_ordered = offsets(sort_idx);
      offsets_to_replace = offsets_ordered(1:D_count);

      Tmix_R = H_TR; Tmix_G = H_TG; Tmix_B = H_TB;
      for k = 1:length(offsets_to_replace)
        off = offsets_to_replace(k);
        if off >= 0
          i_vals = 1:(N - off); j_vals = i_vals + off;
        else
          i_vals = 1 - off : N; j_vals = i_vals + off;
        end
        for t = 1:length(i_vals)
          i = i_vals(t); j = j_vals(t);
          Tmix_R(i,j) = D_TR(i,j);
          Tmix_G(i,j) = D_TG(i,j);
          Tmix_B(i,j) = D_TB(i,j);
        end
      end

      % ---------------- inverse reconstruct ----------------
      recon_mix_R = fwht2d(Tmix_R) / (N * N);
      recon_mix_G = fwht2d(Tmix_G) / (N * N);
      recon_mix_B = fwht2d(Tmix_B) / (N * N);
      recon_mix = cat(3, recon_mix_R, recon_mix_G, recon_mix_B);

      % healthy reconstruction for mask/background
      recon_h_R = fwht2d(H_TR) / (N * N);
      recon_h_G = fwht2d(H_TG) / (N * N);
      recon_h_B = fwht2d(H_TB) / (N * N);
      recon_h = cat(3, recon_h_R, recon_h_G, recon_h_B);

      % save intermediate images (optional) - commented out to avoid clutter
      % imwrite(uint8(min(max(round(recon_mix),0),255)), fullfile(out_dir, sprintf('%s__%s_raw_mix.png', Hname, Dname)));
      % imwrite(uint8(min(max(round(recon_h),0),255)), fullfile(out_dir, sprintf('%s__%s_healthy.png', Hname, Dname)));

      % ---------------- build leaf mask from healthy reconstruction ----------------
      Gh = double(recon_h(:,:,2));
      Rh = double(recon_h(:,:,1));
      Bh = double(recon_h(:,:,3));
      gain = 1.05; min_th = 40;
      mask = (Gh > gain * Rh) & (Gh > gain * Bh) & (Gh > min_th);
      maskd = double(mask);
      if feather_sigma > 0
        maskd = imgauss_blur_fallback(maskd, feather_sigma);
        maskd = (maskd - min(maskd(:))) / (max(maskd(:)) - min(maskd(:)) + eps);
      end
      maskf = maskd > 0.25;
      if feather_sigma > 0
        maskf = double(imgauss_blur_fallback(double(maskf), feather_sigma));
        maskf = (maskf - min(maskf(:))) / (max(maskf(:)) - min(maskf(:)) + eps);
      end
      mask_final = min(max(maskf,0),1);

      % ---------------- composite blended leaf over healthy background ----------------
      blend_d = double(recon_mix);
      healthy_d = double(recon_h);
      mask3 = repmat(mask_final, [1 1 3]);
      final_d = blend_d .* mask3 + healthy_d .* (1 - mask3);
      final_u8 = uint8(min(max(round(final_d), 0), 255));

      % optional denoise
      if do_denoise
        try
          final_u8(:,:,1) = medfilt2(final_u8(:,:,1), [3 3]);
          final_u8(:,:,2) = medfilt2(final_u8(:,:,2), [3 3]);
          final_u8(:,:,3) = medfilt2(final_u8(:,:,3), [3 3]);
        catch
          final_u8 = apply_gaussian_blur(final_u8, 0.8);
        end
      end

      % ---------------- save result ----------------
      outname = fullfile(out_dir, sprintf('mix_%s__%s_alpha%g.png', Hname, Dname, alpha_diag));
      imwrite(final_u8, outname);
      fprintf('Saved: %s\n', outname);

    end % diseased loop
  end % healthy loop

  fprintf('All pairs processed. Outputs in %s\n', out_dir);
end

% ---------------- helper: prepare image -> 128x128 RGB ----------------
function img_rgb = prepare_rgb_resize(I, N)
  if ndims(I) == 2, I = repmat(I, [1 1 3]); end
  if size(I,3) > 3, I = I(:,:,1:3); end
  img_rgb = imresize(I, [N N]);
  img_rgb = uint8(img_rgb);
end

% ---------------- helper: 2D FWHT (same as previous) ----------------
function Y = fwht2d(X)
  [r,c] = size(X);
  if r ~= c, error('fwht2d: requires square matrix'); end
  N = r; Y = zeros(size(X));
  for i = 1:N, Y(i,:) = fwht1d(X(i,:)); end
  for j = 1:N, Y(:,j) = fwht1d(Y(:,j)')'; end
end

function y = fwht1d(x)
  x = x(:)'; N = length(x);
  if bitand(N, N-1) ~= 0, error('fwht1d: length must be power of two'); end
  y = x; h = 1;
  while h < N
    for i = 1:2*h:N
      for j = 0:h-1
        u = y(i+j); v = y(i+j+h);
        y(i+j) = u + v; y(i+j+h) = u - v;
      end
    end
    h = 2*h;
  end
end

% ---------------- helper: gaussian blur fallback for mask ----------------
function out = imgauss_blur_fallback(img, sigma)
  try
    out = imgaussfilt(img, sigma);
  catch
    k = max(3, ceil(6*sigma));
    if mod(k,2) == 0, k = k+1; end
    h = fspecial('gaussian', k, sigma);
    out = imfilter(img, h, 'replicate');
  end
end

% ---------------- helper: gaussian blur fallback for color images ----------------
function out = apply_gaussian_blur(img, sigma)
  try
    out = imgaussfilt(img, sigma);
  catch
    k = max(3, ceil(6*sigma));
    if mod(k,2) == 0, k = k+1; end
    h = fspecial('gaussian', k, sigma);
    out = img;
    for ch = 1:size(img,3)
      out(:,:,ch) = imfilter(img(:,:,ch), h, 'replicate');
    end
  end
end

