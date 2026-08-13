import { HttpClient } from '@angular/common/http';
import { Injectable, inject } from '@angular/core';
import { Observable } from 'rxjs';

export interface SystemStatus {
  status: 'healthy' | 'degraded';
  mongodb: 'connected' | 'disconnected';
  vector_index: 'ready' | 'not_initialized';
  local_model: 'loaded' | 'not_loaded';
  zero_egress: boolean;
}

@Injectable({ providedIn: 'root' })
export class SystemStatusService {
  private readonly http = inject(HttpClient);

  getStatus(): Observable<SystemStatus> {
    return this.http.get<SystemStatus>('/api/system/status');
  }
}
