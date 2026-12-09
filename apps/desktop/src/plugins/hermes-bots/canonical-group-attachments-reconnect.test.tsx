import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import type { ComponentProps } from 'react'
import { afterEach, expect, it, vi } from 'vitest'

const request = vi.hoisted(() => vi.fn())
const socket = vi.hoisted(() => ({ state: undefined as undefined | { get: () => string; set: (state: string) => void } }))

vi.mock('@hermes/plugin-sdk', async () => {
  const { captureGroupRequests } = await import('./canonical-group-contract-test-utils')
  const { atom } = await import('nanostores')
  socket.state = atom('open')

  return {
    ...await (await import('./group-test-utils')).pluginSdkMock({}),
    randomUuid: (await import('@hermes/shared')).randomUuid,
    host: {
      requestProfile: captureGroupRequests(request).request,
      state: { connectionId: atom('remote-owner'), gateway: socket.state, profile: atom('reviewer') }
    },
    Button: (props: ComponentProps<'button'>) => <button {...props} />
  }
})
vi.mock('./canonical-group-labels', () => ({
  useCanonicalGroupLabels: () => ({ attachFiles: 'Attach files', download: 'Download',
    removeAttachment: 'Remove', uploadFailed: 'Attachment failed' })
}))

import { CanonicalGroupAttachments } from './canonical-group-attachments'
import { offersGroupMethod, useGroupMethods } from './canonical-group-capabilities'

const binding = { connectionId: 'remote-owner', profile: 'reviewer', roomId: 'room' }
afterEach(() => { cleanup(); request.mockReset(); socket.state?.set('open') })

// The composer as the room workspace wires it: the attach control follows the room's advertised methods.
function Composer({ onChange }: { onChange: (attachments: unknown[]) => void }) {
  const methods = useGroupMethods(binding)

  return <form><CanonicalGroupAttachments attachments={[]} binding={binding} disabled={false} onChange={onChange}
    uploads={offersGroupMethod(methods, 'groups.attachment.upload')} /></form>
}

// A phone browser closes the page's socket while its file chooser is in front. The reopened socket
// forgets the room's methods until they are read again; the file chosen meanwhile must still upload.
it('uploads a file chosen while the socket was down and the room methods were being read again', async () => {
  const file = new File([new Uint8Array([80, 75, 3, 4])], 'packet.zip', { type: 'application/zip' })
  const uploaded = { attachment_id: 'zip-one', kind: 'file', name: file.name, mime: file.type, size: 4 }
  request.mockImplementation(async (_route, method) => {
    if (socket.state?.get() !== 'open') {throw new Error('Hermes gateway is not connected')}

    if (method === 'groups.capabilities') {return { methods: ['groups.attachment.upload'] }}

    if (method === 'groups.attachment.upload') {return { ...uploaded }}
    throw new Error('Unknown gateway method')
  })
  const changed = vi.fn()
  const view = render(<Composer onChange={changed} />)
  fireEvent.click(await screen.findByRole('button', { name: 'Attach files' }))
  const chooser = view.container.querySelector('input')!

  act(() => socket.state?.set('closed'))
  fireEvent.change(chooser, { target: { files: [file] } })
  act(() => socket.state?.set('open'))

  await waitFor(() => expect(changed).toHaveBeenCalledWith([uploaded]), { timeout: 4000 })
  await screen.findByRole('button', { name: 'Attach files' })
})

it('still offers no attach control while the room has not confirmed uploads', async () => {
  request.mockImplementation(async (_route, method) => {
    if (method === 'groups.capabilities') {return { methods: ['groups.log'] }}
    throw new Error('Unknown gateway method')
  })
  render(<Composer onChange={vi.fn()} />)
  await waitFor(() => expect(request).toHaveBeenCalled())
  await new Promise(resolve => setTimeout(resolve, 50))
  expect(screen.queryByRole('button', { name: 'Attach files' })).toBeNull()
})

