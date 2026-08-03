import { ChangeDetectionStrategy, Component, OnInit, inject, signal } from '@angular/core';
import { MatButtonModule } from '@angular/material/button';
import { MatToolbarModule } from '@angular/material/toolbar';
import { RouterLink, RouterLinkActive, RouterOutlet } from '@angular/router';
import { SystemStatus, SystemStatusService } from './services/system-status.service';

@Component({
  selector: 'app-root',
  imports: [MatButtonModule, MatToolbarModule, RouterLink, RouterLinkActive, RouterOutlet],
  templateUrl: './app.html',
  styleUrl: './app.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class App implements OnInit {
  private readonly systemStatusService = inject(SystemStatusService);

  protected readonly systemStatus = signal<SystemStatus | null>(null);
  protected readonly backendUnavailable = signal(false);

  ngOnInit(): void {
    this.systemStatusService.getStatus().subscribe({
      next: (status) => this.systemStatus.set(status),
      error: () => this.backendUnavailable.set(true),
    });
  }
}
