import type { Express } from 'express';
import { createGatewayApp } from '../server.ts';

let appPromise: Promise<Express> | null = null;

export default async function handler(req: any, res: any) {
  if (!appPromise) {
    appPromise = createGatewayApp();
  }
  const app = await appPromise;
  return app(req, res);
}
