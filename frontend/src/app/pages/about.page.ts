import { ChangeDetectionStrategy, Component } from '@angular/core';

@Component({
  selector: 'app-about-page',
  template: `
    <section class="page-heading">
      <p class="eyebrow">About</p>
      <h1>VeriDossier</h1>
      <p class="lede">
        VeriDossier explores private, evidence-grounded regulatory intelligence for life-sciences
        teams.
      </p>

      <p class="about-byline">
        Built by
        <a href="https://antoniososa.ca" target="_blank" rel="noopener noreferrer">Antonio Sosa</a>,
        a software engineer transitioning into AI engineering.
      </p>
    </section>
  `,
  styleUrl: './page.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class AboutPage {}
