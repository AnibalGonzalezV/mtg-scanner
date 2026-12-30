export interface ReleaseArtifactDescriptor {
  filename: string;
  url: string;
}

export interface ReleaseProvider {
  readonly name: string;
  getAssetUrl(tag: string, filename: string): string;
}

/**
 * Default $0 CDN provider backed by GitHub Releases (`data-latest` + `data-YYYY-MM-DD`).
 */
export class GitHubReleaseProvider implements ReleaseProvider {
  public readonly name = 'github-releases';

  constructor(private readonly baseUrl: string) {}

  getAssetUrl(tag: string, filename: string): string {
    const cleanBase = this.baseUrl.replace(/\/+$/, '');
    return `${cleanBase}/releases/download/${encodeURIComponent(tag)}/${encodeURIComponent(filename)}`;
  }
}

/**
 * Drop-in provider stub ready for migrating distribution to Cloudflare R2 (free tier, $0 egress).
 */
export class CloudflareR2ReleaseProvider implements ReleaseProvider {
  public readonly name = 'cloudflare-r2';

  constructor(private readonly publicBucketUrl: string) {}

  getAssetUrl(tag: string, filename: string): string {
    const cleanBase = this.publicBucketUrl.replace(/\/+$/, '');
    return `${cleanBase}/${encodeURIComponent(tag)}/${encodeURIComponent(filename)}`;
  }
}

export function createReleaseProvider(baseUrl: string): ReleaseProvider {
  if (process.env.ASSET_PROVIDER === 'r2' && process.env.R2_PUBLIC_URL) {
    return new CloudflareR2ReleaseProvider(process.env.R2_PUBLIC_URL);
  }
  return new GitHubReleaseProvider(baseUrl);
}
