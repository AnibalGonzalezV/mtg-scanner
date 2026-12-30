import { createHash } from 'node:crypto';
import { createReadStream, createWriteStream } from 'node:fs';
import { mkdir, rename, stat, unlink } from 'node:fs/promises';
import { dirname } from 'node:path';
import { pipeline } from 'node:stream/promises';
import { createGzip } from 'node:zlib';

export async function sha256File(filePath: string): Promise<string> {
  const hash = createHash('sha256');
  const stream = createReadStream(filePath);
  for await (const chunk of stream) {
    hash.update(chunk as Buffer);
  }
  return hash.digest('hex');
}

export async function gzipFile(
  srcPath: string,
  destPath: string,
  level = 9
): Promise<{ sizeBytes: number; sha256: string }> {
  await mkdir(dirname(destPath), { recursive: true });
  const partPath = `${destPath}.part`;
  try {
    await pipeline(
      createReadStream(srcPath),
      createGzip({ level }),
      createWriteStream(partPath)
    );
    await rename(partPath, destPath);
    const [info, sha256] = await Promise.all([stat(destPath), sha256File(destPath)]);
    return { sizeBytes: info.size, sha256 };
  } catch (err) {
    await unlink(partPath).catch(() => undefined);
    throw err;
  }
}
